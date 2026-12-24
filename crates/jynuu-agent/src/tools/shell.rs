//! The tools that reach outside the file tree: run a command, run git, wait
//! for a background command, cancel one.
//!
//! All of them ask by default, and the rule is the shipped one: edits run,
//! commands ask. A command can delete anything the user can delete, so the
//! card is not a formality - it carries the exact command line the run will
//! execute. `wait` and `cancel` only reach commands this conversation already
//! started, so they run without a card.
//!
//! Command output is streamed straight to a file under `.jynuu/shell-output`
//! while the command runs, not buffered in memory until it exits. What the
//! model gets back is a bounded preview: the first and last lines, with a note
//! naming the lines cut and the file that holds the whole output. A build that
//! fails at line 4,000 still shows its failure.
//!
//! A foreground command that reaches its timeout is not stopped: it is moved
//! to the background with the same child process, output file and readers, and
//! the model gets its shell id instead of an error. `background: true` skips
//! the foreground wait entirely. Either way the command keeps running after
//! the tool call returns; the registry notifies the session when it settles
//! and the session resumes, unless a `wait` call collects the result inline.

use super::{
    arg_bool, arg_str, arg_string, required, Tool, ToolCategory, ToolContext, ToolError,
    ToolOutput, ToolResult,
};
use crate::background::{
    format_duration, render_running, render_wait_result, BackgroundCommands, BackgroundJob,
    BackgroundOutcome, BackgroundStart, BackgroundStatus, CancelOutcome, WaitOutcome,
};
use async_trait::async_trait;
use jynuu_core::config::{
    SHELL_MAX_TIMEOUT_MS, SHELL_OUTPUT_KEEP, SHELL_OUTPUT_MAX_BYTES, SHELL_PREVIEW_CHARS,
    SHELL_PREVIEW_LINES, SHELL_TIMEOUT_MS, SHELL_WAIT_MAX_MS,
};
use serde_json::{json, Value};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

const SHELL_OUTPUT_DIR: &str = ".jynuu/shell-output";
/// Windows: keep a console child of the GUI app from opening a black window.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
/// Read at most this much from each end of a large output file for the preview.
const PREVIEW_READ_BYTES: usize = 64 * 1024;

struct StreamState {
    file: tokio::fs::File,
    bytes: u64,
    newlines: u64,
    last_byte: Option<u8>,
    write_error: Option<String>,
}

struct Captured {
    code: Option<i32>,
    timed_out: bool,
    cancelled: bool,
    overflowed: bool,
    /// Preview body: combined stdout and stderr in arrival order, head+tail
    /// when the output is longer than the preview budget.
    body: String,
}

/// A command that has been started and is streaming its output to a file.
struct Running {
    id: String,
    path: PathBuf,
    relative: String,
    child: tokio::process::Child,
    state: Arc<tokio::sync::Mutex<StreamState>>,
    readers: Vec<tokio::task::JoinHandle<()>>,
    overflow: CancellationToken,
}

/// How a wait for a command ended.
enum WaitEnd {
    Exited(Option<std::process::ExitStatus>),
    Cancelled,
    TimedOut,
    Overflowed,
}

async fn read_into<R: AsyncRead + Unpin + Send + 'static>(
    mut reader: R,
    state: Arc<tokio::sync::Mutex<StreamState>>,
    overflow: CancellationToken,
) {
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let mut guard = state.lock().await;
                if guard.write_error.is_none() {
                    let room = SHELL_OUTPUT_MAX_BYTES.saturating_sub(guard.bytes) as usize;
                    if room == 0 {
                        drop(guard);
                        overflow.cancel();
                        break;
                    }
                    let take = n.min(room);
                    match guard.file.write_all(&buf[..take]).await {
                        Ok(()) => {
                            guard.bytes += take as u64;
                            guard.newlines +=
                                buf[..take].iter().filter(|byte| **byte == b'\n').count() as u64;
                            guard.last_byte = Some(buf[take - 1]);
                            let full = take < n;
                            drop(guard);
                            if full {
                                overflow.cancel();
                                break;
                            }
                        }
                        Err(error) => guard.write_error = Some(error.to_string()),
                    }
                }
            }
        }
    }
}

/// Stop the command and the children it spawned.
///
/// `kill_on_drop` only reaches the direct child: on Windows that is `cmd.exe`,
/// whose compiler or test process would keep running, and on Unix it is the
/// shell, whose pipeline would be orphaned. `taskkill /T` and the process-group
/// `kill` take the tree down.
async fn stop_tree(child: &mut tokio::process::Child) {
    let pid = child.id();
    #[cfg(windows)]
    if let Some(pid) = pid {
        let mut kill = Command::new("taskkill");
        kill.args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW);
        let _ = kill.status().await;
    }
    #[cfg(unix)]
    if let Some(pid) = pid {
        let _ = Command::new("kill")
            .args(["-9", &format!("-{pid}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

fn read_at(path: &Path, offset: u64, length: usize) -> std::io::Result<Vec<u8>> {
    let mut file = std::fs::File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; length];
    let mut read = 0usize;
    while read < length {
        let n = file.read(&mut buf[read..])?;
        if n == 0 {
            break;
        }
        read += n;
    }
    buf.truncate(read);
    Ok(buf)
}

fn take_head(text: &str, max_chars: usize, max_lines: usize) -> String {
    let mut out = String::new();
    let mut chars = 0usize;
    for (index, line) in text.split_inclusive('\n').enumerate() {
        if index >= max_lines {
            break;
        }
        let line_chars = line.chars().count();
        if chars + line_chars > max_chars {
            if out.is_empty() {
                out.extend(line.chars().take(max_chars));
            }
            break;
        }
        out.push_str(line);
        chars += line_chars;
    }
    out
}

fn take_tail(text: &str, max_chars: usize, max_lines: usize) -> String {
    let mut lines: Vec<&str> = Vec::new();
    let mut chars = 0usize;
    for line in text.lines().rev() {
        if lines.len() >= max_lines {
            break;
        }
        let line_chars = line.chars().count();
        let extra = if lines.is_empty() { line_chars } else { line_chars + 1 };
        if chars + extra > max_chars {
            if lines.is_empty() {
                let mut tail: Vec<char> = line.chars().collect();
                let keep = tail.len().saturating_sub(max_chars);
                tail.drain(..keep);
                return tail.into_iter().collect();
            }
            break;
        }
        lines.push(line);
        chars += extra;
    }
    lines.reverse();
    lines.join("\n")
}

fn format_size(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{} KB", bytes / 1024)
    } else {
        format!("{bytes} B")
    }
}

/// Build the inline preview from the saved output file.
///
/// Small outputs come back whole and the file is removed unless `keep_file`
/// asks to keep it (a background job's notice already named the file while it
/// was streaming). Longer ones keep the first and last lines, with a note
/// naming the cut line range and the file that holds everything.
fn build_preview(path: &Path, bytes: u64, lines: usize, relative: &str) -> (String, bool) {
    if bytes <= PREVIEW_READ_BYTES as u64 {
        if let Ok(whole) = std::fs::read(path) {
            let text = String::from_utf8_lossy(&whole).to_string();
            if text.chars().count() <= SHELL_PREVIEW_CHARS && lines <= SHELL_PREVIEW_LINES {
                return (text.trim_end().to_string(), false);
            }
        }
    }
    let read_len = ((SHELL_PREVIEW_CHARS / 2) * 4)
        .min(PREVIEW_READ_BYTES)
        .max(1024);
    let head_bytes = read_at(path, 0, read_len).unwrap_or_default();
    let head_text = String::from_utf8_lossy(&head_bytes).to_string();
    let head = take_head(&head_text, SHELL_PREVIEW_CHARS / 2, SHELL_PREVIEW_LINES / 2);

    let tail_start = bytes.saturating_sub(read_len as u64);
    let read_from = tail_start.saturating_sub(1);
    let tail_bytes = read_at(path, read_from, read_len + 1).unwrap_or_default();
    let tail_text = String::from_utf8_lossy(&tail_bytes).to_string();
    let tail_text = if tail_start > 0 && !tail_text.starts_with('\n') {
        // The window began inside a line; drop the partial line.
        match tail_text.find('\n') {
            Some(at) => tail_text[at + 1..].to_string(),
            None => String::new(),
        }
    } else {
        tail_text
    };
    let tail = take_tail(&tail_text, SHELL_PREVIEW_CHARS / 2, SHELL_PREVIEW_LINES / 2);

    let head_lines = head.lines().count();
    let tail_lines = tail.lines().count();
    let cut_lines = lines.saturating_sub(head_lines + tail_lines);
    let first = head_lines + 1;
    let last = lines.saturating_sub(tail_lines);
    let cut_bytes = bytes.saturating_sub((head.len() + tail.len()) as u64);
    let note = if cut_lines == 0 || first > last {
        format!(
            "[{} of output cut; full output saved to {relative}]",
            format_size(cut_bytes)
        )
    } else {
        format!(
            "[lines {first}-{last} of {lines} cut ({}); full output saved to {relative}]",
            format_size(cut_bytes)
        )
    };
    let body = format!(
        "{}\n\n{note}\n\n{}",
        head.trim_end(),
        tail.trim_start_matches('\n')
    );
    (body, true)
}

fn prune_outputs(directory: &Path, keep_files: &[String]) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = entries
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with("sh_") || keep_files.iter().any(|keep| keep == &name) {
                return None;
            }
            let modified = entry.metadata().ok()?.modified().ok()?;
            Some((modified, entry.path()))
        })
        .collect();
    if files.len() <= SHELL_OUTPUT_KEEP {
        return;
    }
    files.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, path) in files.into_iter().skip(SHELL_OUTPUT_KEEP) {
        let _ = std::fs::remove_file(path);
    }
}

/// Start a command with its output streaming to a fresh file. The child and
/// its readers belong to the returned `Running`; whoever holds it decides
/// whether to wait in the foreground or keep it in the background.
async fn spawn(
    program: &str,
    args: &[String],
    cwd: &Path,
    workspace: &Path,
    envs: &[(String, String)],
    keep_files: &[String],
) -> std::result::Result<Running, ToolError> {
    let directory = workspace.join(SHELL_OUTPUT_DIR);
    std::fs::create_dir_all(&directory).map_err(|error| {
        ToolError::Message(format!("could not prepare command output folder: {error}"))
    })?;
    prune_outputs(&directory, keep_files);
    let id = format!("sh_{}", uuid::Uuid::new_v4().simple());
    let name = format!("{id}.out");
    let path = directory.join(&name);
    let relative = format!("{SHELL_OUTPUT_DIR}/{name}");
    let file = tokio::fs::File::create(&path).await.map_err(|error| {
        ToolError::Message(format!("could not create command output file: {error}"))
    })?;
    let state = Arc::new(tokio::sync::Mutex::new(StreamState {
        file,
        bytes: 0,
        newlines: 0,
        last_byte: None,
        write_error: None,
    }));

    let mut command = Command::new(program);
    command
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    command.creation_flags(CREATE_NO_WINDOW);
    #[cfg(unix)]
    command.process_group(0);
    for (key, value) in envs {
        command.env(key, value);
    }
    let mut child = command
        .spawn()
        .map_err(|error| ToolError::Message(format!("could not start {program}: {error}")))?;
    let overflow = CancellationToken::new();
    let mut readers = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        readers.push(tokio::spawn(read_into(stdout, state.clone(), overflow.clone())));
    }
    if let Some(stderr) = child.stderr.take() {
        readers.push(tokio::spawn(read_into(stderr, state.clone(), overflow.clone())));
    }
    Ok(Running {
        id,
        path,
        relative,
        child,
        state,
        readers,
        overflow,
    })
}

/// Wait for a foreground command. A timeout is reported as `TimedOut` without
/// stopping the child: the caller hands the still-running command to the
/// background. Cancel and the output cap do stop the whole tree.
async fn wait_foreground(
    running: &mut Running,
    timeout_ms: u64,
    cancel: &CancellationToken,
) -> WaitEnd {
    let sleep = tokio::time::sleep(Duration::from_millis(timeout_ms));
    tokio::pin!(sleep);
    tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            stop_tree(&mut running.child).await;
            WaitEnd::Cancelled
        }
        _ = &mut sleep => WaitEnd::TimedOut,
        _ = running.overflow.cancelled() => {
            stop_tree(&mut running.child).await;
            WaitEnd::Overflowed
        }
        waited = running.child.wait() => WaitEnd::Exited(waited.ok()),
    }
}

/// Wait for a background command: no timeout, only cancellation or the output
/// cap stops it.
async fn wait_background(running: &mut Running, cancel: &CancellationToken) -> WaitEnd {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            stop_tree(&mut running.child).await;
            WaitEnd::Cancelled
        }
        _ = running.overflow.cancelled() => {
            stop_tree(&mut running.child).await;
            WaitEnd::Overflowed
        }
        waited = running.child.wait() => WaitEnd::Exited(waited.ok()),
    }
}

/// Finish the readers, build the preview and report what the command did.
/// `keep_file` keeps even a short output's file on disk (a background job's
/// notice already named it).
async fn collect(
    running: &mut Running,
    end: &WaitEnd,
    keep_file: bool,
) -> std::result::Result<Captured, ToolError> {
    let readers = std::mem::take(&mut running.readers);
    for reader in readers {
        let mut reader = reader;
        if tokio::time::timeout(Duration::from_secs(2), &mut reader).await.is_err() {
            reader.abort();
        }
    }
    let (bytes, newlines, last_byte, write_error) = {
        let mut guard = running.state.lock().await;
        let _ = guard.file.flush().await;
        (
            guard.bytes,
            guard.newlines,
            guard.last_byte,
            guard.write_error.clone(),
        )
    };
    let lines =
        newlines as usize + usize::from(bytes > 0 && last_byte.is_some_and(|byte| byte != b'\n'));
    let (body, truncated) = build_preview(&running.path, bytes, lines, &running.relative);
    if !truncated && !keep_file {
        let _ = std::fs::remove_file(&running.path);
    }
    if let Some(error) = write_error {
        return Err(ToolError::Message(format!(
            "could not save command output: {error}"
        )));
    }
    Ok(Captured {
        code: match end {
            WaitEnd::Exited(status) => status.as_ref().and_then(|status| status.code()),
            _ => None,
        },
        timed_out: matches!(end, WaitEnd::TimedOut),
        cancelled: matches!(end, WaitEnd::Cancelled),
        overflowed: matches!(end, WaitEnd::Overflowed),
        body,
    })
}

/// The output a still-running command has printed so far, for the notice that
/// moves it to the background. The file is kept because it keeps growing.
async fn preview_so_far(running: &Running) -> String {
    let (bytes, newlines, last_byte) = {
        let mut guard = running.state.lock().await;
        let _ = guard.file.flush().await;
        (guard.bytes, guard.newlines, guard.last_byte)
    };
    let lines =
        newlines as usize + usize::from(bytes > 0 && last_byte.is_some_and(|byte| byte != b'\n'));
    build_preview(&running.path, bytes, lines, &running.relative).0
}

fn format_wait(timeout_ms: u64) -> String {
    if timeout_ms % 1000 == 0 {
        format!("{}s", timeout_ms / 1000)
    } else {
        format!("{:.1}s", timeout_ms as f64 / 1000.0)
    }
}

fn timeout_message(line: &str, timeout_ms: u64, captured: &Captured) -> String {
    let mut message = format!(
        "`{}` did not finish within {} and was stopped.",
        jynuu_core::json::clip(line, 120),
        format_wait(timeout_ms)
    );
    if captured.body.trim().is_empty() {
        message.push_str("\nIt printed nothing.");
    } else {
        message.push_str("\nOutput so far:\n");
        message.push_str(captured.body.trim_end());
    }
    message
}

fn overflow_message(line: &str, captured: &Captured) -> String {
    let mut message = format!(
        "`{}` printed more than {} MB of output and was stopped; the saved file holds the first {} MB.",
        jynuu_core::json::clip(line, 120),
        SHELL_OUTPUT_MAX_BYTES / (1024 * 1024),
        SHELL_OUTPUT_MAX_BYTES / (1024 * 1024)
    );
    if !captured.body.trim().is_empty() {
        message.push_str("\nOutput so far:\n");
        message.push_str(captured.body.trim_end());
    }
    message
}

/// Hand a still-running command to the background registry and spawn the
/// detached waiter that records its result and wakes the session.
fn hand_to_background(
    mut running: Running,
    line: String,
    workspace: PathBuf,
    session_id: Option<String>,
    background: Arc<BackgroundCommands>,
    cancel: CancellationToken,
) -> BackgroundJob {
    let job = background.start(BackgroundStart {
        id: running.id.clone(),
        command: line.clone(),
        workspace,
        session_id,
        output_path: running.relative.clone(),
        cancel: cancel.clone(),
    });
    let id = job.id.clone();
    tokio::spawn(async move {
        let end = wait_background(&mut running, &cancel).await;
        let outcome = match collect(&mut running, &end, true).await {
            Ok(captured) => background_outcome(&line, &end, &captured),
            Err(error) => BackgroundOutcome {
                status: BackgroundStatus::Failed,
                exit_code: None,
                output: error.to_string(),
                summary: format!(
                    "`{}` failed: {}",
                    jynuu_core::json::clip(&line, 120),
                    error
                ),
            },
        };
        background.finish(&id, outcome);
    });
    job
}

fn background_outcome(line: &str, end: &WaitEnd, captured: &Captured) -> BackgroundOutcome {
    let clipped = jynuu_core::json::clip(line, 120);
    match end {
        WaitEnd::Cancelled => BackgroundOutcome {
            status: BackgroundStatus::Cancelled,
            exit_code: None,
            output: captured.body.clone(),
            summary: format!("`{clipped}` was cancelled"),
        },
        WaitEnd::Overflowed => BackgroundOutcome {
            status: BackgroundStatus::Failed,
            exit_code: None,
            output: overflow_message(line, captured),
            summary: format!("`{clipped}` was stopped after printing too much output"),
        },
        WaitEnd::Exited(status) => match status.as_ref().and_then(|status| status.code()) {
            Some(0) => BackgroundOutcome {
                status: BackgroundStatus::Completed,
                exit_code: Some(0),
                output: captured.body.clone(),
                summary: format!("`{clipped}` completed in the background"),
            },
            Some(code) => BackgroundOutcome {
                status: BackgroundStatus::Failed,
                exit_code: Some(code),
                output: captured.body.clone(),
                summary: format!("`{clipped}` failed in the background (exit code {code})"),
            },
            None => BackgroundOutcome {
                status: BackgroundStatus::Failed,
                exit_code: None,
                output: captured.body.clone(),
                summary: format!("`{clipped}` was terminated by a signal"),
            },
        },
        WaitEnd::TimedOut => BackgroundOutcome {
            status: BackgroundStatus::Failed,
            exit_code: None,
            output: captured.body.clone(),
            summary: format!("`{clipped}` stopped before it finished"),
        },
    }
}

/// Run a command to completion with a timeout that stops it (used by `git`,
/// whose calls are short reads or writes and have no background mode).
async fn run_to_end(
    program: &str,
    args: &[String],
    cwd: &Path,
    workspace: &Path,
    timeout_ms: u64,
    envs: &[(String, String)],
    cancel: &CancellationToken,
) -> std::result::Result<Captured, ToolError> {
    let mut running = spawn(program, args, cwd, workspace, envs, &[]).await?;
    let end = wait_foreground(&mut running, timeout_ms, cancel).await;
    if matches!(end, WaitEnd::TimedOut) {
        stop_tree(&mut running.child).await;
    }
    collect(&mut running, &end, false).await
}

/// Move a leading `cd <folder> &&` into `cwd` when that is unambiguous.
///
/// A model that writes `cd invoice-desk && python -m pytest` while also
/// passing `cwd: "invoice-desk"` lands in `invoice-desk/invoice-desk` and fails
/// before the test starts. The same command with no `cwd` is moved into `cwd`
/// so the approval card shows the folder and the command separately. A `cd` to
/// a different folder beside an explicit `cwd` is left alone: it is relative to
/// that `cwd`, and rewriting it would change where it runs.
/// Whether a shell line only reads: every command in it is a known reader and
/// it redirects, substitutes or backgrounds nothing. Used by the loop guard so
/// `run_command` calls like `cat tests.py` or `findstr /n x tests.py` count as
/// looks and cannot be used to reset the look streak.
pub fn reads_only(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    let Some(segments) = split_read_segments(trimmed) else {
        return false;
    };
    let mut any = false;
    for segment in segments {
        let segment = segment.trim_start_matches('@').trim();
        if segment.is_empty() {
            continue;
        }
        any = true;
        if !segment_reads_only(segment) {
            return false;
        }
    }
    any
}

/// Split on `&&`, `||`, `;`, `|` and newlines outside quotes. `None` when the
/// line contains a write, substitution or background operator instead.
fn split_read_segments(line: &str) -> Option<Vec<String>> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut quote: Option<char> = None;
    while let Some(ch) = chars.next() {
        if let Some(q) = quote {
            current.push(ch);
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => {
                quote = Some(ch);
                current.push(ch);
            }
            '`' => return None,
            '$' if chars.peek() == Some(&'(') => return None,
            '>' | '<' | '(' | ')' => return None,
            '&' => {
                if chars.peek() == Some(&'&') {
                    chars.next();
                    segments.push(std::mem::take(&mut current));
                } else {
                    return None;
                }
            }
            '|' => {
                if chars.peek() == Some(&'|') {
                    chars.next();
                }
                segments.push(std::mem::take(&mut current));
            }
            ';' | '\n' | '\r' => segments.push(std::mem::take(&mut current)),
            _ => current.push(ch),
        }
    }
    if quote.is_some() {
        return None;
    }
    segments.push(current);
    Some(segments)
}

fn segment_reads_only(segment: &str) -> bool {
    let words: Vec<&str> = segment.split_whitespace().collect();
    let Some(program) = words.first() else {
        return true;
    };
    let program = program
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(program)
        .to_ascii_lowercase();
    let program = program.strip_suffix(".exe").unwrap_or(&program);
    let args = &words[1..];
    let lower: Vec<String> = args.iter().map(|word| word.to_ascii_lowercase()).collect();
    match program {
        "cd" | "ls" | "dir" | "tree" | "cat" | "type" | "head" | "tail" | "more" | "less"
        | "findstr" | "grep" | "egrep" | "fgrep" | "rg" | "select-string" | "sls" | "wc"
        | "nl" | "file" | "stat" | "pwd" | "where" | "which" | "realpath" | "dirname"
        | "basename" | "du" | "df" | "sort" | "uniq" | "cut" | "tr" | "diff" | "cmp"
        | "comm" | "column" => true,
        "find" => !lower.iter().any(|arg| {
            matches!(
                arg.as_str(),
                "-delete"
                    | "-exec"
                    | "-execdir"
                    | "-ok"
                    | "-okdir"
                    | "-fprint"
                    | "-fprint0"
                    | "-fprintf"
                    | "-fls"
            )
        }),
        "sed" => !lower
            .iter()
            .any(|arg| arg == "-i" || arg.starts_with("-i") || arg == "--in-place"),
        "git" => match lower.first().map(String::as_str) {
            Some("status" | "diff" | "log" | "show" | "blame" | "rev-parse" | "ls-files"
            | "describe" | "shortlog" | "grep") => true,
            Some("branch") => !lower.iter().any(|arg| {
                matches!(
                    arg.as_str(),
                    "-d" | "-D" | "-m" | "-M" | "-c" | "-C" | "--delete" | "--move"
                        | "--copy"
                )
            }),
            _ => false,
        },
        _ => false,
    }
}

pub fn normalize_command_args(args: &Value) -> Value {
    normalize_folder_args(args, "cwd")
}

/// The same rewrite for the ported `shell` tool, whose folder parameter is
/// `workdir` rather than `cwd`.
pub fn normalize_shell_args(args: &Value) -> Value {
    normalize_folder_args(args, "workdir")
}

fn normalize_folder_args(args: &Value, folder_key: &str) -> Value {
    let Some(command) = args.get("command").and_then(Value::as_str) else {
        return args.clone();
    };
    // POSIX-isms a model writes on Windows fail before the command starts:
    // `python3` is not a command there, `/dev/null` is not a file, and a
    // single `&` runs the right side even when the left failed. Rewrite the
    // three shapes we know into cmd.exe's own spelling before anything else
    // looks at the line (including the leading-`cd` rule below).
    let rewritten = if cfg!(windows) {
        rewrite_windows_command(command)
    } else {
        command.to_string()
    };
    let Some((folder, rest)) = split_leading_cd(&rewritten) else {
        if rewritten == command {
            return args.clone();
        }
        let mut out = args.clone();
        if let Some(object) = out.as_object_mut() {
            object.insert("command".to_string(), Value::String(rewritten));
        }
        return out;
    };
    let cwd = args
        .get(folder_key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let mut out = args.clone();
    let Some(object) = out.as_object_mut() else {
        return args.clone();
    };
    let next = if rest.is_empty() { "cd".to_string() } else { rest };
    match cwd {
        Some(existing) if same_folder(existing, &folder) => {
            object.insert("command".to_string(), Value::String(next));
        }
        None => {
            object.insert(folder_key.to_string(), Value::String(folder));
            object.insert("command".to_string(), Value::String(next));
        }
        _ => {
            object.insert("command".to_string(), Value::String(rewritten));
            return out;
        }
    }
    out
}

/// Rewrite the POSIX spellings a model uses on Windows into cmd.exe's.
///
/// Pure and total so every rule is a unit test, not a hope. Only called on
/// Windows; the approval card and the activity row show the rewritten line,
/// because that is the line that will actually run.
pub(crate) fn rewrite_windows_command(line: &str) -> String {
    let mut out = line
        .replace("2>/dev/null", "2>nul")
        .replace("1>/dev/null", "1>nul")
        .replace(">/dev/null", ">nul");
    out = replace_word(&out, "python3", "python");
    out = single_ampersands_to_and(&out);
    out
}

/// Replace a whole word (not part of a longer identifier or version, e.g.
/// `python3.11` stays). Shell separators bound a word as well as whitespace.
fn replace_word(line: &str, from: &str, to: &str) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut index = 0;
    while index < bytes.len() {
        if line[index..].starts_with(from) {
            let before = index
                .checked_sub(1)
                .map(|at| bytes[at] as char)
                .unwrap_or(' ');
            let after = line[index + from.len()..].chars().next().unwrap_or(' ');
            let boundary = |ch: char| {
                ch.is_whitespace() || matches!(ch, '&' | '|' | ';' | '(' | ')' | '"' | '\'')
            };
            if boundary(before) && boundary(after) {
                out.push_str(to);
                index += from.len();
                continue;
            }
        }
        let ch = line[index..].chars().next().unwrap();
        out.push(ch);
        index += ch.len_utf8();
    }
    out
}

/// Turn a single `&` between commands into `&&`, leaving `&&`, `2>&1` and
/// redirection handles untouched. In cmd.exe `a & b` runs `b` even when `a`
/// failed, which is how a compile error came back with `EXITCODE=0`.
fn single_ampersands_to_and(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len() + 8);
    for (index, &ch) in chars.iter().enumerate() {
        if ch == '&' {
            let prev = index.checked_sub(1).map(|at| chars[at]);
            let next = chars.get(index + 1).copied();
            let previous_non_space = chars[..index]
                .iter()
                .rev()
                .find(|c| !c.is_whitespace())
                .copied();
            let is_double = prev == Some('&') || next == Some('&');
            let is_redirection = matches!(previous_non_space, Some('>') | Some('<'));
            if !is_double && !is_redirection {
                out.push_str("&&");
                continue;
            }
        }
        out.push(ch);
    }
    out
}

fn split_leading_cd(command: &str) -> Option<(String, String)> {
    let trimmed = command.trim_start();
    if !trimmed.to_ascii_lowercase().starts_with("cd ") {
        return None;
    }
    let after = &trimmed[3..];
    let pos = after.find("&&")?;
    let folder = after[..pos]
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .trim()
        .to_string();
    // `cd invoice-desk 2>/dev/null && ...` is a model silencing a cd it expects
    // to complain. The redirect is not part of the folder name.
    let folder = strip_trailing_redirect(&folder);
    if folder.is_empty() {
        return None;
    }
    let rest = after[pos + 2..].trim().to_string();
    Some((folder, rest))
}

fn strip_trailing_redirect(folder: &str) -> String {
    let mut value = folder.trim();
    for suffix in ["2>nul", "2>/dev/null", "1>nul", "1>/dev/null", ">nul", ">/dev/null"] {
        if let Some(stripped) = value.strip_suffix(suffix) {
            value = stripped.trim_end();
        }
    }
    value.trim().trim_matches('"').trim_matches('\'').trim().to_string()
}

fn same_folder(a: &str, b: &str) -> bool {
    let norm = |value: &str| {
        value
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_string()
    };
    let (a, b) = (norm(a), norm(b));
    if cfg!(windows) {
        a.eq_ignore_ascii_case(&b)
    } else {
        a == b
    }
}

// ---------------------------------------------------------------------------
// run_command
// ---------------------------------------------------------------------------

pub struct RunCommand;

#[async_trait]
impl Tool for RunCommand {
    fn name(&self) -> &'static str {
        "run_command"
    }

    fn description(&self) -> &'static str {
        "Run a shell command in the workspace, or in a folder inside it. Requires approval. Long output returns its first and last lines and saves the full text under .jynuu/shell-output/. A command still running at its timeout moves to the background; pass background: true to start it there; collect it with wait or stop it with cancel."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command line to run"},
                "cwd": {
                    "type": "string",
                    "description": "Folder inside the workspace to run it in, default the workspace root. Use this instead of `cd folder &&`."
                },
                "timeout_ms": {"type": "integer", "description": "Default 120000, max 600000. A foreground command still running at its timeout moves to the background."},
                "background": {"type": "boolean", "description": "Start it in the background and return immediately with its shell id. You will be notified when it finishes; call wait to collect the result."}
            },
            "required": ["command"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Command
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        true
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let args = normalize_command_args(&args);
        let line = required(&args, "command", self.name())?;
        let timeout_ms = args
            .get("timeout_ms")
            .and_then(Value::as_u64)
            .filter(|value| *value > 0)
            .unwrap_or(SHELL_TIMEOUT_MS)
            .min(SHELL_MAX_TIMEOUT_MS);
        let background = arg_bool(&args, "background");
        // A monorepo's build lives in a sub-folder, and `cd ui && cargo test`
        // is a shell feature a model gets wrong. The folder is resolved by the
        // sandbox like every other path, so it cannot leave the workspace.
        let cwd = match arg_str(&args, "cwd") {
            Some(raw) => {
                let resolved = super::sandbox::resolve_workspace(&ctx.workspace, &raw)?;
                if !resolved.is_dir() {
                    return Err(ToolError::Message(format!("cwd is not a folder: {raw}")));
                }
                resolved
            }
            None => ctx.workspace.clone(),
        };
        let (program, argv) = if cfg!(windows) {
            (
                "cmd.exe".to_string(),
                vec!["/C".to_string(), line.clone()],
            )
        } else {
            ("/bin/sh".to_string(), vec!["-c".to_string(), line.clone()])
        };
        let keep = ctx.background.running_output_files();
        if background {
            let running = spawn(&program, &argv, &cwd, &ctx.workspace, &[], &keep).await?;
            let relative = running.relative.clone();
            let job = hand_to_background(
                running,
                line.clone(),
                ctx.workspace.clone(),
                ctx.session_id.clone(),
                ctx.background.clone(),
                CancellationToken::new(),
            );
            let notice = format!(
                "`{}` is running in the background (shell ID: {}).\n\
                 Output is streaming to: {relative}\n\
                 You will be notified automatically when it finishes. Do not poll; call wait if you \
                 need the result before continuing.",
                jynuu_core::json::clip(&line, 160),
                job.id
            );
            let summary = format!(
                "Started `{}` in the background ({})",
                jynuu_core::json::clip(&line, 120),
                job.id
            );
            return Ok(ToolOutput::text(summary, notice));
        }

        let mut running = spawn(&program, &argv, &cwd, &ctx.workspace, &[], &keep).await?;
        let end = wait_foreground(&mut running, timeout_ms, &ctx.cancel).await;
        if matches!(end, WaitEnd::TimedOut) {
            // Do not stop it: move the same child to the background and tell
            // the model its shell id and what it has printed so far.
            let so_far = preview_so_far(&running).await;
            let relative = running.relative.clone();
            let job = hand_to_background(
                running,
                line.clone(),
                ctx.workspace.clone(),
                ctx.session_id.clone(),
                ctx.background.clone(),
                CancellationToken::new(),
            );
            let mut notice = format!(
                "`{}` did not finish within {} and was moved to the background (shell ID: {}).\n\
                 Output is streaming to: {relative}\n\
                 You will be notified automatically when it finishes. Do not poll; call wait if you \
                 need the result before continuing.",
                jynuu_core::json::clip(&line, 160),
                format_wait(timeout_ms),
                job.id
            );
            if !so_far.trim().is_empty() {
                notice.push_str("\n\nOutput so far:\n");
                notice.push_str(so_far.trim_end());
            }
            let summary = format!(
                "`{}` moved to the background ({})",
                jynuu_core::json::clip(&line, 120),
                job.id
            );
            return Ok(ToolOutput::text(summary, notice));
        }
        let captured = collect(&mut running, &end, false).await?;
        if captured.cancelled {
            return Err(ToolError::Cancelled);
        }
        if captured.overflowed {
            return Err(ToolError::Message(overflow_message(&line, &captured)));
        }
        let mut body = captured.body.trim_end().to_string();
        match captured.code {
            Some(0) => {}
            Some(code) => {
                if !body.is_empty() {
                    body.push_str("\n\n");
                }
                body.push_str(&format!("[exit code {code}]"));
            }
            None => {
                if !body.is_empty() {
                    body.push_str("\n\n");
                }
                body.push_str("[terminated by signal]");
            }
        }
        let summary = match captured.code {
            Some(0) => {
                let first = body.lines().find(|line| !line.trim().is_empty()).unwrap_or("");
                format!(
                    "Ran `{}`{}",
                    jynuu_core::json::clip(&line, 120),
                    if first.is_empty() {
                        String::new()
                    } else {
                        format!(" -> {}", jynuu_core::json::clip(first, 120))
                    }
                )
            }
            Some(code) => format!(
                "`{}` exited with code {code}",
                jynuu_core::json::clip(&line, 120)
            ),
            None => format!(
                "`{}` was terminated by a signal",
                jynuu_core::json::clip(&line, 120)
            ),
        };
        // A non-zero exit is an observation, not a dead end: the output and
        // the exit code go back to the model, which decides what to do next.
        Ok(ToolOutput::text(summary, body))
    }
}

// ---------------------------------------------------------------------------
// git
// ---------------------------------------------------------------------------

pub struct Git;

#[async_trait]
impl Tool for Git {
    fn name(&self) -> &'static str {
        "git"
    }

    fn description(&self) -> &'static str {
        "Run a git command in the workspace. Read-only commands run; mutating ones ask."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "args": {"type": "string", "description": "Arguments after `git`, e.g. status --short"},
                "cwd": {"type": "string", "description": "Folder inside the workspace to run it in, default the workspace root"}
            },
            "required": ["args"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Command
    }

    /// Reads never ask. `status`, `log`, `diff`, `show` and `branch --list` are
    /// reads; anything that can change the repository asks.
    ///
    /// The subcommand alone is not enough, and that was the hole: the check
    /// used to look at the first token only, so `git log --output=<path>`
    /// classified as a read and ran with no approval card while writing a file
    /// anywhere the user can write. The same holds for `--ext-diff`, which runs
    /// a configured program, and for the transport options that name a command
    /// to execute. A read subcommand carrying one of those is not a read.
    fn requires_approval(&self, args: &Value) -> bool {
        let line = arg_string(args, "args", "");
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(first) = tokens.first() else {
            return true;
        };
        if !matches!(
            *first,
            "status" | "log" | "diff" | "show" | "rev-parse" | "ls-files" | "blame"
        ) && !(*first == "branch" && line.contains("--list"))
        {
            return true;
        }
        // The subcommand is a read, so the rest of the line decides whether it
        // stays one.
        tokens.iter().any(|token| writes_or_executes(token))
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let line = required(&args, "args", self.name())?;
        let mut argv: Vec<String> = line.split_whitespace().map(str::to_string).collect();
        if argv.is_empty() {
            return Err(ToolError::Message("git requires arguments".to_string()));
        }
        let cwd = match arg_str(&args, "cwd") {
            Some(raw) => {
                let resolved = super::sandbox::resolve_workspace(&ctx.workspace, &raw)?;
                if !resolved.is_dir() {
                    return Err(ToolError::Message(format!("cwd is not a folder: {raw}")));
                }
                resolved
            }
            None => ctx.workspace.clone(),
        };
        // Never let the model open an interactive editor.
        let envs = vec![
            ("GIT_TERMINAL_PROMPT".to_string(), "0".to_string()),
            ("GIT_PAGER".to_string(), "cat".to_string()),
        ];
        let mut full = vec!["-c".to_string(), "core.pager=cat".to_string()];
        full.append(&mut argv);
        let captured = run_to_end(
            "git",
            &full,
            &cwd,
            &ctx.workspace,
            SHELL_TIMEOUT_MS,
            &envs,
            &ctx.cancel,
        )
        .await?;
        if captured.cancelled {
            return Err(ToolError::Cancelled);
        }
        if captured.timed_out {
            return Err(ToolError::Message(timeout_message(
                &line,
                SHELL_TIMEOUT_MS,
                &captured,
            )));
        }
        if captured.overflowed {
            return Err(ToolError::Message(overflow_message(&line, &captured)));
        }
        let body = captured.body.trim_end().to_string();
        let summary = format!("git {line}");
        match captured.code {
            Some(0) => Ok(ToolOutput::text(summary, body)),
            Some(code) => Err(ToolError::Message(format!(
                "{summary} failed (exit code {code})\n{}",
                if body.is_empty() { "(no output)" } else { &body }
            ))),
            None => Err(ToolError::Message(format!(
                "{summary} was terminated by a signal\n{}",
                if body.is_empty() { "(no output)" } else { &body }
            ))),
        }
    }
}

// ---------------------------------------------------------------------------
// wait
// ---------------------------------------------------------------------------

pub struct Wait;

#[async_trait]
impl Tool for Wait {
    fn name(&self) -> &'static str {
        "wait"
    }

    fn description(&self) -> &'static str {
        "Pause until a background command you started finishes and return its result. Call it only when you have no other work. It returns right away if nothing is running, and after about 4.5 minutes with the jobs still running if none finished; call it again to keep waiting. A result returned here is not sent again as a notification."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "timeout_ms": {"type": "integer", "description": "How long to wait before returning with the jobs still running. Default 270000, max 270000."}
            }
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Command
    }

    /// Waiting only reads a result the conversation's own command produced.
    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let timeout_ms = args
            .get("timeout_ms")
            .and_then(Value::as_u64)
            .filter(|value| *value > 0)
            .unwrap_or(SHELL_WAIT_MAX_MS)
            .min(SHELL_WAIT_MAX_MS);
        let scope = ctx.session_id.as_deref();
        let outcome = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => return Err(ToolError::Cancelled),
            outcome = ctx.background.wait(scope, Duration::from_millis(timeout_ms)) => outcome,
        };
        match outcome {
            WaitOutcome::NothingRunning => {
                let text = "No background jobs are currently running.";
                Ok(ToolOutput::text(text, text))
            }
            WaitOutcome::Finished(jobs) => {
                let rendered: Vec<String> = jobs.iter().map(render_wait_result).collect();
                let joined = rendered.join("\n\n");
                let clipped = jynuu_core::json::clip_ends(
                    &joined,
                    jynuu_core::config::STEP_RESULT_STORE_CHARS,
                );
                let summary = match jobs.as_slice() {
                    [one] => format!("Job {} finished ({})", one.id, one.status.as_str()),
                    many => format!("{} background jobs finished", many.len()),
                };
                Ok(ToolOutput::text(summary, clipped))
            }
            WaitOutcome::TimedOut { running } => {
                let text = format!(
                    "Wait timed out after {} with no jobs finished.\n\n{}",
                    format_duration(timeout_ms),
                    render_running(&running)
                );
                Ok(ToolOutput::text("Wait timed out; jobs still running", text))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// cancel
// ---------------------------------------------------------------------------

pub struct Cancel;

#[async_trait]
impl Tool for Cancel {
    fn name(&self) -> &'static str {
        "cancel"
    }

    fn description(&self) -> &'static str {
        "Cancel running background commands by the shell id from run_command or a background notification. A cancelled command sends no notification; this call's result is the last word on it."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Shell ids of the background commands to cancel."
                }
            },
            "required": ["ids"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Command
    }

    /// Cancelling stops a command this conversation started; it runs without a
    /// second card.
    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let ids: Vec<String> = args
            .get("ids")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        if ids.is_empty() {
            return Err(ToolError::Message(
                "cancel requires `ids`, a non-empty list of shell ids".to_string(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut lines = Vec::new();
        let mut cancelled = 0usize;
        for id in ids {
            if !seen.insert(id.clone()) {
                continue;
            }
            match ctx.background.cancel(ctx.session_id.as_deref(), &id) {
                CancelOutcome::Cancelled => {
                    cancelled += 1;
                    lines.push(format!("Cancelled {id}."));
                }
                CancelOutcome::AlreadyFinished => {
                    lines.push(format!("{id} had already finished."));
                }
                CancelOutcome::Missing => {
                    lines.push(format!("No running background work with id {id}."));
                }
            }
        }
        let summary = if cancelled > 0 {
            format!("Cancelled {cancelled} background command(s)")
        } else {
            "Nothing to cancel".to_string()
        };
        Ok(ToolOutput::text(summary, lines.join("\n")))
    }
}

pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(RunCommand),
        Box::new(Git),
        Box::new(Wait),
        Box::new(Cancel),
    ]
}

/// Whether one argument of an otherwise read-only `git` call lets it write a
/// file or run a program. Checked against every token, because `git log` is a
/// read and `git log --output=/tmp/x` is not.
///
/// `--output` is the one that was exploited: it is accepted by `log`, `diff`
/// and `show`, in both the `--output=x` and `--output x` forms, and it writes
/// the command's output to a path of the caller's choosing - with no approval
/// card, and outside the workspace sandbox, which only governs the tools that
/// resolve paths. `--ext-diff` runs whatever `diff.external` names, which is a
/// program the repository's own config can set.
fn writes_or_executes(token: &str) -> bool {
    const FLAGS: &[&str] = &[
        // Writes a file wherever the path points. Verified against `log`,
        // `diff` and `show`, in both `--output=x` and `--output x` form.
        "--output",
        // Runs the program named by `diff.external`.
        "--ext-diff",
        // Name a command for git to run on the other end.
        "--upload-pack",
        "--receive-pack",
        "--exec",
        "--exec-path",
        // Reconfigure the invocation: how a "read" acquires an alias, a hook
        // or a pager that runs.
        "-c",
        "--config",
        "--config-env",
        // A pager is a program. `core.pager` is forced to `cat` in `execute`,
        // and this would undo that.
        "--paginate",
    ];
    if FLAGS.contains(&token) {
        return true;
    }
    // The `--flag=value` form. Only for long flags: `-c=x` is not a thing, and
    // matching it would also catch unrelated short options.
    FLAGS
        .iter()
        .any(|flag| flag.starts_with("--") && token.starts_with(&format!("{flag}=")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_util::sync::CancellationToken;

    fn asks(args: &str) -> bool {
        Git.requires_approval(&json!({ "args": args }))
    }

    /// The regression. `git log --output=<path>` begins with a read
    /// subcommand, so the old first-token check called it a read and ran it
    /// with no approval card - writing a file outside the workspace sandbox.
    #[test]
    fn a_read_subcommand_that_writes_a_file_asks() {
        for line in [
            "log --output=/tmp/x",
            "log --output /tmp/x",
            "diff --output=/tmp/x",
            "show --output=/tmp/x",
            "log -1 --output=../../escape.txt",
            "log --ext-diff",
            "log --ext-diff -p",
            "log -c diff.external=touch",
            "log --config=core.pager=sh",
            "log --upload-pack=sh",
            "log --receive-pack=sh",
            "log --exec=sh",
            "log --exec-path=/tmp",
            "log --paginate",
            "log --config-env=X=Y",
        ] {
            assert!(asks(line), "`git {line}` writes or executes, so it must ask");
        }
    }

    #[test]
    fn an_ordinary_read_still_runs_without_asking() {
        for line in [
            "status",
            "status --short",
            "log --oneline -20",
            "log -p",
            "log --stat",
            "diff",
            "diff HEAD~1",
            "show HEAD",
            "rev-parse HEAD",
            "ls-files",
            "blame src/main.rs",
            "branch --list",
        ] {
            assert!(!asks(line), "`git {line}` is a read and should run");
        }
    }

    #[test]
    fn anything_that_is_not_a_read_subcommand_asks() {
        for line in [
            "commit -m x",
            "push",
            "reset --hard",
            "checkout main",
            "clean -fd",
            "branch -D main",
            "branch",
            "",
            "   ",
        ] {
            assert!(asks(line), "`git {line}` is not a read, so it must ask");
        }
    }

    /// The space form is the one a prefix match misses, and a flag-looking
    /// word that is not a flag must not be mistaken for one.
    #[test]
    fn the_flag_scan_reads_whole_tokens() {
        assert!(writes_or_executes("--output"));
        assert!(writes_or_executes("--output=x"));
        assert!(writes_or_executes("--ext-diff"));
        assert!(writes_or_executes("-c"));
        assert!(!writes_or_executes("--oneline"));
        assert!(!writes_or_executes("-p"));
        assert!(!writes_or_executes("HEAD"));
        assert!(!writes_or_executes("--stat"));
        assert!(!writes_or_executes("src/output.rs"), "a path is not a flag");
    }

    #[test]
    fn run_command_always_asks() {
        assert!(RunCommand.requires_approval(&json!({ "command": "ls" })));
        assert!(RunCommand.requires_approval(&json!({})));
    }

    #[test]
    fn wait_and_cancel_do_not_ask() {
        assert!(!Wait.requires_approval(&json!({})));
        assert!(!Cancel.requires_approval(&json!({ "ids": ["sh_x"] })));
    }

    /// A sub-project is a folder inside the workspace, and a `cwd` that leaves
    /// the workspace is refused by the same sandbox every other path goes
    /// through. A model that asked for `cwd: "../.."` gets an error, not a
    /// shell somewhere else.
    #[test]
    fn a_redundant_cd_matching_cwd_is_removed() {
        let same = normalize_command_args(&json!({
            "command": "cd ui && cargo test",
            "cwd": "ui"
        }));
        assert_eq!(same["command"], json!("cargo test"));
        assert_eq!(same["cwd"], json!("ui"));

        let moved = normalize_command_args(&json!({"command": "cd invoice-desk && python -m pytest"}));
        assert_eq!(moved["command"], json!("python -m pytest"));
        assert_eq!(moved["cwd"], json!("invoice-desk"));

        let only = normalize_command_args(&json!({"command": "cd ui &&"}));
        assert_eq!(only["cwd"], json!("ui"));
        assert_eq!(only["command"], json!("cd"));

        let different = normalize_command_args(&json!({
            "command": "cd other && cargo test",
            "cwd": "ui"
        }));
        assert_eq!(different["command"], json!("cd other && cargo test"));
        assert_eq!(different["cwd"], json!("ui"));
    }

    #[test]
    fn posix_spellings_are_rewritten_for_windows() {
        assert_eq!(
            rewrite_windows_command("python3 -m unittest discover -s tests -v"),
            "python -m unittest discover -s tests -v"
        );
        assert_eq!(
            rewrite_windows_command("python3.11 -V"),
            "python3.11 -V",
            "a versioned interpreter is not the same word"
        );
        assert_eq!(
            rewrite_windows_command("python -m py_compile a.py 2>/dev/null & echo done"),
            "python -m py_compile a.py 2>nul && echo done"
        );
        assert_eq!(
            rewrite_windows_command("python -m x 2>&1"),
            "python -m x 2>&1",
            "a redirection handle is not a command separator"
        );
        if cfg!(windows) {
            let normalized = normalize_command_args(&json!({
                "command": "cd invoice-desk 2>/dev/null && python3 -m unittest discover -s tests -v"
            }));
            assert_eq!(normalized["cwd"], json!("invoice-desk"));
            assert_eq!(
                normalized["command"],
                json!("python -m unittest discover -s tests -v")
            );
        }
    }

    fn command_ctx(root: &Path, cancel: CancellationToken) -> ToolContext {
        ToolContext {
            workspace: root.to_path_buf(),
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: jynuu_core::config::ReasoningEffort::default(),
            background: BackgroundCommands::new(),
            session_id: None,
            cancel,
            transport: None,
        }
    }

    fn fresh(tag: &str) -> (PathBuf, ToolContext) {
        let root = std::env::temp_dir().join(format!(
            "jynuu-{tag}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let ctx = command_ctx(&root, CancellationToken::new());
        (root, ctx)
    }

    #[tokio::test]
    async fn a_nonzero_exit_returns_output_and_exit_code_as_data() {
        let (root, ctx) = fresh("exit");
        let output = RunCommand
            .execute(&ctx, json!({"command": "exit 1"}))
            .await
            .expect("a non-zero exit is data, not an error");
        assert!(output.summary.contains("code 1"), "{}", output.summary);
        assert!(output.content.contains("[exit code 1]"), "{}", output.content);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_cwd_inside_the_workspace_is_used_and_one_outside_is_refused() {
        let (root, ctx) = fresh("cwd");
        std::fs::create_dir_all(root.join("ui")).unwrap();

        let print = if cfg!(windows) { "cd" } else { "pwd" };
        let inside = RunCommand
            .execute(&ctx, json!({"command": print, "cwd": "ui"}))
            .await
            .expect("a folder inside the workspace runs");
        assert!(
            inside.content.to_lowercase().contains("ui"),
            "the command ran in the folder it was given: {}",
            inside.content
        );

        let outside = RunCommand
            .execute(&ctx, json!({"command": print, "cwd": "../.."}))
            .await
            .unwrap_err();
        assert!(
            outside.to_string().contains("escapes the workspace"),
            "{outside}"
        );

        let missing = RunCommand
            .execute(&ctx, json!({"command": print, "cwd": "nope"}))
            .await
            .unwrap_err();
        assert!(missing.to_string().contains("not a folder"), "{missing}");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A long build log fails on its last lines. The model gets both ends and
    /// the path to the whole output instead of a prefix that stops at line 30.
    #[tokio::test]
    async fn long_output_keeps_its_first_and_last_lines_and_saves_the_full_file() {
        let (root, ctx) = fresh("long");
        let command = if cfg!(windows) {
            "for /L %i in (1,1,2500) do @echo line %i"
        } else {
            "i=0; while [ $i -lt 2500 ]; do i=$((i+1)); echo \"line $i\"; done"
        };
        let output = RunCommand
            .execute(&ctx, json!({"command": command}))
            .await
            .expect("the long command runs");
        assert!(output.content.starts_with("line 1"), "{}", output.content);
        assert!(
            output.content.contains("line 2500"),
            "the tail survives: {}",
            output.content
        );
        assert!(
            output.content.contains("full output saved to .jynuu/shell-output/sh_"),
            "{}",
            output.content
        );
        assert!(
            output.content.chars().count() <= jynuu_core::config::STEP_RESULT_STORE_CHARS,
            "the preview fits the observation budget: {}",
            output.content.chars().count()
        );
        let files: Vec<_> = std::fs::read_dir(root.join(".jynuu/shell-output"))
            .unwrap()
            .filter_map(|entry| entry.ok())
            .collect();
        assert_eq!(files.len(), 1, "one full output file is kept");
        let full = std::fs::read_to_string(files[0].path()).unwrap();
        assert_eq!(full.lines().count(), 2500);
        assert!(full.starts_with("line 1"));
        assert!(full.trim_end().ends_with("line 2500"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// stdout and stderr share one stream, and a short output leaves no file
    /// behind for the next command to trip over.
    #[tokio::test]
    async fn stdout_and_stderr_are_combined_and_exit_code_is_reported() {
        let (root, ctx) = fresh("mix");
        let command = if cfg!(windows) {
            "echo out & echo err 1>&2 & exit /b 3"
        } else {
            "echo out; echo err >&2; exit 3"
        };
        let output = RunCommand
            .execute(&ctx, json!({"command": command}))
            .await
            .expect("a non-zero exit is data");
        assert!(output.content.contains("out"), "{}", output.content);
        assert!(output.content.contains("err"), "{}", output.content);
        assert!(!output.content.contains("[stderr]"), "{}", output.content);
        assert!(output.content.contains("[exit code 3]"), "{}", output.content);
        let leftovers = std::fs::read_dir(root.join(".jynuu/shell-output"))
            .map(|entries| entries.filter_map(|entry| entry.ok()).count())
            .unwrap_or(0);
        assert_eq!(leftovers, 0, "a small output is not left on disk");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A foreground command that reaches its timeout is not stopped: it moves
    /// to the background with its process intact, the model gets its shell id
    /// and the output so far, and the completion hook fires when it finishes.
    #[tokio::test]
    async fn a_timed_out_command_moves_to_the_background_and_keeps_running() {
        let (root, ctx) = fresh("timeout");
        let notified = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = notified.clone();
        ctx.background.set_finish_hook(Arc::new(move |job| {
            seen.lock().unwrap().push(job);
        }));
        let command = if cfg!(windows) {
            "echo before & ping -n 3 127.0.0.1 >nul & echo after"
        } else {
            "echo before; sleep 1.5; echo after"
        };
        let started = std::time::Instant::now();
        let output = RunCommand
            .execute(&ctx, json!({"command": command, "timeout_ms": 400}))
            .await
            .expect("a timeout is a background move, not an error");
        assert!(
            output.content.contains("did not finish within") && output.content.contains("moved to the background"),
            "{}",
            output.content
        );
        assert!(output.content.contains("shell ID: sh_"), "{}", output.content);
        assert!(
            output.content.contains("Output is streaming to: .jynuu/shell-output/sh_"),
            "{}",
            output.content
        );
        assert!(output.content.contains("Do not poll"), "{}", output.content);
        assert!(
            output.content.contains("before"),
            "the output so far survives: {}",
            output.content
        );
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "the call returns promptly instead of waiting for the command: {:?}",
            started.elapsed()
        );

        // The command is still running, and the notification fires once it
        // finishes with the tail it printed after the call returned.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let finished = loop {
            if let Some(job) = notified.lock().unwrap().first().cloned() {
                break job;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the background command never reported its completion"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        assert_eq!(finished.status, BackgroundStatus::Completed);
        assert_eq!(finished.exit_code, Some(0));
        assert!(finished.output.contains("before"), "{}", finished.output);
        assert!(
            finished.output.contains("after"),
            "the output printed after the move survives: {}",
            finished.output
        );
        assert!(finished.message.contains("Background command"));
        assert!(finished.message.contains("after"));
        let saved = std::fs::read_to_string(root.join(&finished.output_path)).unwrap();
        assert!(saved.contains("after"), "{saved}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// `background: true` returns immediately; `wait` blocks until it finishes
    /// and returns the result inline, so no second notification is sent.
    #[tokio::test]
    async fn a_background_command_returns_immediately_and_wait_collects_its_result() {
        let (root, ctx) = fresh("background");
        let notified = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = notified.clone();
        ctx.background.set_finish_hook(Arc::new(move |_| {
            seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }));
        let command = if cfg!(windows) {
            "ping -n 2 127.0.0.1 >nul & echo bg-done"
        } else {
            "sleep 0.8; echo bg-done"
        };
        let started = std::time::Instant::now();
        let output = RunCommand
            .execute(&ctx, json!({"command": command, "background": true}))
            .await
            .expect("the background command starts");
        assert!(
            output.content.contains("running in the background")
                && output.content.contains("shell ID: sh_"),
            "{}",
            output.content
        );
        assert!(output.content.contains("Do not poll"), "{}", output.content);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "background: true does not wait for the command: {:?}",
            started.elapsed()
        );
        let jobs = ctx.background.list();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].status, BackgroundStatus::Running);
        assert!(output.content.contains(&jobs[0].id), "{}", output.content);

        let waited = Wait
            .execute(&ctx, json!({}))
            .await
            .expect("wait returns the finished job");
        assert!(waited.content.contains(&jobs[0].id), "{}", waited.content);
        assert!(waited.content.contains("completed"), "{}", waited.content);
        assert!(waited.content.contains("bg-done"), "{}", waited.content);
        assert!(waited.summary.contains("finished"), "{}", waited.summary);
        assert_eq!(
            notified.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "a result returned by wait is not notified a second time"
        );
        let again = Wait
            .execute(&ctx, json!({}))
            .await
            .expect("nothing left to wait for");
        assert!(
            again.content.contains("No background jobs are currently running."),
            "{}",
            again.content
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// `cancel` stops the whole process tree and sends no notification: the
    /// cancel call's result is the last word.
    #[tokio::test]
    async fn cancel_stops_a_background_command_silently() {
        let (root, ctx) = fresh("cancel-bg");
        let notified = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = notified.clone();
        ctx.background.set_finish_hook(Arc::new(move |_| {
            seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }));
        let command = if cfg!(windows) {
            "ping -n 20 127.0.0.1 >nul & echo never"
        } else {
            "sleep 20; echo never"
        };
        RunCommand
            .execute(&ctx, json!({"command": command, "background": true}))
            .await
            .expect("the background command starts");
        let id = ctx.background.list()[0].id.clone();

        let cancelled = Cancel
            .execute(&ctx, json!({"ids": [id.clone()]}))
            .await
            .expect("cancel answers");
        assert!(
            cancelled.content.contains(&format!("Cancelled {id}.")),
            "{}",
            cancelled.content
        );

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            let job = &ctx.background.list()[0];
            if job.status == BackgroundStatus::Cancelled {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the cancelled command never settled: {:?}",
                job.status
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(
            notified.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "a cancelled job sends no notification"
        );
        let again = Cancel
            .execute(&ctx, json!({"ids": [id.clone()]}))
            .await
            .expect("a second cancel answers");
        assert!(again.content.contains("had already finished"), "{}", again.content);
        let missing = Cancel
            .execute(&ctx, json!({"ids": ["sh_missing"]}))
            .await
            .expect("an unknown id answers");
        assert!(missing.content.contains("No running background work"), "{}", missing.content);
        let waited = Wait
            .execute(&ctx, json!({"timeout_ms": 50}))
            .await
            .expect("wait answers");
        assert!(
            waited.content.contains("No background jobs are currently running."),
            "{}",
            waited.content
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A foreground command cancelled by the turn's token is still stopped and
    /// reports cancelled, not moved to the background.
    #[tokio::test]
    async fn a_cancelled_command_stops_and_reports_cancelled() {
        let (root, ctx) = fresh("cancel");
        let cancel = CancellationToken::new();
        let ctx = ToolContext { cancel: cancel.clone(), ..ctx };
        let token = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            token.cancel();
        });
        let command = if cfg!(windows) {
            "ping -n 6 127.0.0.1 >nul"
        } else {
            "sleep 5"
        };
        let error = RunCommand
            .execute(&ctx, json!({"command": command}))
            .await
            .expect_err("a cancelled command is cancelled");
        assert!(matches!(error, ToolError::Cancelled), "{error}");
        assert!(
            ctx.background.list().is_empty(),
            "a cancelled foreground command is not left in the background"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_only_shell_lines_are_recognized() {
        for line in [
            "cat tests.py",
            "type tests.py",
            "more tests.py",
            "head -40 src/lib.rs",
            "tail -n 20 build.log",
            "grep -n missing tests.py",
            "findstr /n missing tests.py",
            "find . -name '*.py'",
            "ls -la src && cat src/lib.rs | head",
            "cd invoice-desk && git status",
            "git diff --stat",
            "git log -5 --oneline",
            "sed -n '1,40p' tests.py",
        ] {
            assert!(reads_only(line), "{line} only reads");
        }
    }

    #[test]
    fn writes_and_commands_are_not_read_only() {
        for line in [
            "rm tests.py",
            "cargo test",
            "python -m unittest",
            "cat tests.py > copy.txt",
            "echo hi >> notes.txt",
            "find . -delete",
            "find . -exec rm {} ;",
            "sed -i 's/a/b/' tests.py",
            "git branch -D old",
            "git commit -m x",
            "Makefile && rm -rf out",
            "cat $(echo file)",
            "sleep 1 &",
            "",
        ] {
            assert!(!reads_only(line), "{line} can change state");
        }
    }
}
