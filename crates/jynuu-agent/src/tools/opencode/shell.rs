//! Port of OpenCode `tool/plugin/shell.ts`, with the shell selection from
//! `shell/select.ts`, the result wording from `shell/result.ts`, and the
//! output-bounding helpers from `tool-output.ts`.
//!
//! `shell` runs one command through the selected shell (`pwsh`/`powershell`
//! on Windows, `bash`/`zsh`/`sh` elsewhere), streams combined stdout and
//! stderr to a file under `.jynuu/shell-output/`, and answers with a bounded
//! preview: whole lines from both ends around OpenCode's cut note, or the
//! whole output when it fits the 2000-line / 50 KiB limits. A foreground
//! command still running at its timeout (default 120 s, capped at 10 minutes)
//! moves to the background with its shell ID; `background: true` starts there
//! directly, and an explicit timeout with `background: true` stops the
//! command. A cancelled call stops the process tree and fails with the output
//! so far.

use crate::background::{
    BackgroundCommands, BackgroundJob, BackgroundOutcome, BackgroundStart, BackgroundStatus,
};
use crate::tools::{arg_bool, sandbox, Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

pub const NAME: &str = "shell";

/// Windows: keep a console child of the GUI app from opening a black window.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// `DEFAULT_TIMEOUT_MS`: the foreground wait when `timeout` is omitted or 0.
pub const DEFAULT_TIMEOUT_MS: u64 = 2 * 60 * 1_000;
/// `MAX_TIMEOUT_MS`: the foreground wait is capped at 10 minutes.
pub const MAX_TIMEOUT_MS: u64 = 10 * 60 * 1_000;
/// `ToolOutput.MAX_LINES`.
pub const MAX_LINES: usize = 2_000;
/// `ToolOutput.MAX_BYTES`: 50 KiB.
pub const MAX_BYTES: usize = 50 * 1024;
/// `INTERRUPT_WAIT`: how long a stopped call waits for its command to exit
/// before settling with the output so far.
pub const INTERRUPT_WAIT_MS: u64 = 500;
/// Workspace-relative folder that holds the full output files.
pub const OUTPUT_DIR: &str = ".jynuu/shell-output";

const BACKGROUND_INSTRUCTION: &str = "You will be notified automatically when the command finishes. The notification will include the command's output. Unless the user explicitly asks otherwise, DO NOT poll for completion, even if you need the final result to continue. Repeatedly sleeping and reading or searching the output file is polling, not useful work. You may read the current output if it lets you do useful work now, but do not repeatedly check it while waiting for the command to finish. Keep working on anything that does not depend on the result. If you have nothing else to do, end your response; you will be resumed automatically when the command finishes.";

const BACKGROUND_INSTRUCTION_WAIT: &str = "You will be notified when the command finishes, with its output. Keep working on anything that doesn't depend on it, and call `wait` when you have nothing else to do. Don't poll, sleep, or re-read its output while waiting.";

const BACKGROUND_PARAMETER_WAIT: &str = "Run the command in the background and return immediately (useful for dev servers and long-running builds). You do not need to use '&' at the end of the command when using this parameter. You will be notified when it completes; call `wait` if you need the result before continuing. Don't poll for completion.";

/// `NON_INTERACTIVE_ENV`: defaults so pagers, prompts, ANSI styling and
/// progress bars do not hang or pollute captured output.
const NON_INTERACTIVE_ENV: &[(&str, &str)] = &[
    ("TERM", "dumb"),
    ("NO_COLOR", "1"),
    ("COLORTERM", ""),
    ("PAGER", "cat"),
    ("GIT_PAGER", "cat"),
    ("GH_PAGER", "cat"),
    ("GIT_TERMINAL_PROMPT", "0"),
    ("GIT_EDITOR", "false"),
    ("GIT_SEQUENCE_EDITOR", "false"),
    ("DEBIAN_FRONTEND", "noninteractive"),
    ("CARGO_TERM_PROGRESS_WHEN", "never"),
    ("PIP_NO_INPUT", "1"),
    ("PIP_PROGRESS_BAR", "off"),
    ("OPENCODE_TERMINAL", "1"),
];

// ---------------------------------------------------------------------------
// Shell selection (`shell/select.ts`)
// ---------------------------------------------------------------------------

struct ShellMeta {
    deny: bool,
    login: bool,
    ps: bool,
}

fn meta(name: &str) -> Option<ShellMeta> {
    let (deny, login, ps) = match name {
        "bash" => (false, true, false),
        "dash" => (false, true, false),
        "fish" => (true, true, false),
        "ksh" => (false, true, false),
        "nu" => (true, false, false),
        "powershell" => (false, false, true),
        "pwsh" => (false, false, true),
        "sh" => (false, true, false),
        "zsh" => (false, true, false),
        _ => return None,
    };
    Some(ShellMeta { deny, login, ps })
}

/// `ShellSelect.name`: the lower-case shell name (`pwsh.exe` → `pwsh`).
pub fn shell_name(file: &str) -> String {
    let normalized = file.replace('\\', "/");
    let base = normalized.rsplit('/').next().unwrap_or(&normalized).to_ascii_lowercase();
    base.strip_suffix(".exe").unwrap_or(&base).to_string()
}

fn compatible(file: &str) -> bool {
    !meta(&shell_name(file)).map(|meta| meta.deny).unwrap_or(false)
}

/// `ShellSelect.args`: the argv that runs `command` through `file`.
pub fn shell_args(file: &str, command: &str) -> Vec<String> {
    let name = shell_name(file);
    if name == "cmd" {
        return vec!["/c".to_string(), command.to_string()];
    }
    if meta(&name).map(|meta| meta.ps).unwrap_or(false) {
        return vec![
            "-NoLogo".to_string(),
            "-NoProfile".to_string(),
            "-NonInteractive".to_string(),
            "-Command".to_string(),
            command.to_string(),
        ];
    }
    if name == "zsh" {
        // zsh aborts the whole line on an unmatched glob; pass it through
        // literally as bash does.
        return vec!["+o".to_string(), "nomatch".to_string(), "-c".to_string(), command.to_string()];
    }
    vec!["-c".to_string(), command.to_string()]
}

fn executable_file(path: &Path) -> bool {
    let Ok(metadata) = std::fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// `which`: the first executable named `name` on `PATH`.
pub fn which(name: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    let extensions: Vec<String> = if cfg!(windows) {
        let pathext = std::env::var("PATHEXT").unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".to_string());
        let mut list = vec![String::new()];
        list.extend(
            pathext
                .split(';')
                .filter(|extension| !extension.is_empty())
                .map(|extension| extension.to_ascii_lowercase()),
        );
        list
    } else {
        vec![String::new()]
    };
    for dir in std::env::split_paths(&path) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        for extension in &extensions {
            let candidate = if extension.is_empty() {
                dir.join(name)
            } else {
                dir.join(format!("{name}{extension}"))
            };
            if executable_file(&candidate) {
                return Some(candidate.to_string_lossy().into_owned());
            }
        }
    }
    None
}

/// `gitbash`: the bash beside git on Windows, when git is installed.
fn gitbash() -> Option<String> {
    if !cfg!(windows) {
        return None;
    }
    let git = which("git")?;
    let bash = Path::new(&git).parent()?.parent()?.join("bin").join("bash.exe");
    let metadata = std::fs::metadata(&bash).ok()?;
    if metadata.len() > 0 {
        Some(bash.to_string_lossy().into_owned())
    } else {
        None
    }
}

fn executable(file: &str) -> Option<String> {
    let normalized = file.replace('\\', "/");
    let rooted = Path::new(&normalized).is_absolute() || normalized.starts_with('/');
    if rooted {
        let path = Path::new(&normalized);
        if executable_file(path) {
            return Some(normalized);
        }
        return None;
    }
    which(&shell_name(file)).or_else(|| Some(normalized))
}

#[cfg(not(windows))]
fn unix_fallback() -> String {
    if cfg!(target_os = "macos") {
        return "/bin/zsh".to_string();
    }
    which("bash").unwrap_or_else(|| "/bin/sh".to_string())
}

/// `ShellSelect.resolve`: the configured shell for this host — `pwsh` then
/// `powershell` then git-bash then `COMSPEC` on Windows; `$SHELL` when it is
/// compatible (not fish/nu), then bash or `/bin/sh` on Unix.
pub fn select_shell() -> String {
    #[cfg(windows)]
    {
        let mut candidates: Vec<String> = Vec::new();
        if let Some(found) = which("pwsh") {
            candidates.push(found);
        }
        if let Some(found) = which("powershell") {
            candidates.push(found);
        }
        if let Some(found) = gitbash() {
            candidates.push(found);
        }
        candidates.push(std::env::var("COMSPEC").unwrap_or_else(|_| "cmd.exe".to_string()));
        for candidate in &candidates {
            if let Some(found) = executable(candidate) {
                return found;
            }
        }
        candidates.into_iter().next().unwrap_or_else(|| "cmd.exe".to_string())
    }
    #[cfg(not(windows))]
    {
        if let Ok(shell) = std::env::var("SHELL") {
            if !shell.is_empty() && compatible(&shell) {
                if let Some(found) = executable(&shell) {
                    return found;
                }
            }
        }
        unix_fallback()
    }
}

fn os_name() -> &'static str {
    match std::env::consts::OS {
        "macos" => "macOS",
        "windows" => "Windows",
        "linux" => "Linux",
        other => other,
    }
}

/// `description(shellName, false, false, false)` from `shell.ts`.
pub fn description(shell: &str) -> String {
    [
        "Execute a shell command and return its output.",
        &format!("Commands run on {} using {shell}.", os_name()),
        "Quote file paths containing spaces or special characters.",
        "Prefer dedicated tools over shell commands when possible.",
        "When output is large, the full result is saved to a file and a truncated preview is returned.",
        "Rely on automatic truncation unless filtering the output is more useful.",
        "Commands still running after their timeout move to the background.",
        "Background commands return immediately, and you will be notified when they complete.",
        "The current session ID is available in the OPENCODE_SESSION_ID environment variable.",
    ]
    .join(" ")
}

fn tool_description() -> &'static str {
    static DESCRIPTION: OnceLock<String> = OnceLock::new();
    DESCRIPTION
        .get_or_init(|| description(&shell_name(&select_shell())))
        .as_str()
}

// ---------------------------------------------------------------------------
// Shell result types and wording (`shell/result.ts`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellStatus {
    Running,
    Exited,
    Timeout,
    Killed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellInfo {
    pub id: String,
    pub status: ShellStatus,
    pub command: String,
    pub cwd: String,
    pub shell: String,
    pub file: String,
    pub pid: Option<u32>,
    pub exit: Option<i32>,
    pub signal: Option<String>,
    pub started_ms: u128,
    pub completed_ms: Option<u128>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Capture {
    pub output: String,
    pub truncated: bool,
    pub killed: Option<String>,
}

/// `ShellResult.Output`: what a finished (or running) command reports.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Output {
    pub output: String,
    pub truncated: bool,
    pub exit: Option<i32>,
    pub signal: Option<String>,
    pub timeout: bool,
    pub killed: Option<String>,
    /// True for the background notice a still-running command returns.
    pub running: bool,
}

pub const UNAVAILABLE_OUTPUT: &str = "Shell command output is no longer available.";

/// `ShellResult.noOutput`.
pub fn no_output(exit: Option<i32>) -> String {
    if exit == Some(0) {
        "(no output, exit code 0)".to_string()
    } else {
        "(no output)".to_string()
    }
}

/// `ShellResult.output`.
pub fn output_of(info: &ShellInfo, capture: Option<&Capture>) -> Output {
    Output {
        output: capture.map(|capture| capture.output.clone()).unwrap_or_else(|| UNAVAILABLE_OUTPUT.to_string()),
        truncated: capture.map(|capture| capture.truncated).unwrap_or(false),
        exit: info.exit,
        signal: info.signal.clone(),
        timeout: info.status == ShellStatus::Timeout,
        killed: capture.and_then(|capture| capture.killed.clone()),
        running: false,
    }
}

fn signal_number(name: &str) -> Option<i32> {
    let number = match name {
        "SIGHUP" => 1,
        "SIGINT" => 2,
        "SIGQUIT" => 3,
        "SIGILL" => 4,
        "SIGTRAP" => 5,
        "SIGABRT" => 6,
        "SIGBUS" => 7,
        "SIGFPE" => 8,
        "SIGKILL" => 9,
        "SIGUSR1" => 10,
        "SIGSEGV" => 11,
        "SIGUSR2" => 12,
        "SIGPIPE" => 13,
        "SIGALRM" => 14,
        "SIGTERM" => 15,
        "SIGSTKFLT" => 16,
        "SIGCHLD" => 17,
        "SIGCONT" => 18,
        "SIGSTOP" => 19,
        "SIGTSTP" => 20,
        "SIGTTIN" => 21,
        "SIGTTOU" => 22,
        "SIGURG" => 23,
        "SIGXCPU" => 24,
        "SIGXFSZ" => 25,
        "SIGVTALRM" => 26,
        "SIGPROF" => 27,
        "SIGWINCH" => 28,
        "SIGIO" => 29,
        "SIGPWR" => 30,
        "SIGSYS" => 31,
        _ => return None,
    };
    Some(number)
}

fn signal_name(number: i32) -> Option<&'static str> {
    Some(match number {
        1 => "SIGHUP",
        2 => "SIGINT",
        3 => "SIGQUIT",
        4 => "SIGILL",
        5 => "SIGTRAP",
        6 => "SIGABRT",
        7 => "SIGBUS",
        8 => "SIGFPE",
        9 => "SIGKILL",
        10 => "SIGUSR1",
        11 => "SIGSEGV",
        12 => "SIGUSR2",
        13 => "SIGPIPE",
        14 => "SIGALRM",
        15 => "SIGTERM",
        16 => "SIGSTKFLT",
        17 => "SIGCHLD",
        18 => "SIGCONT",
        19 => "SIGSTOP",
        20 => "SIGTSTP",
        21 => "SIGTTIN",
        22 => "SIGTTOU",
        23 => "SIGURG",
        24 => "SIGXCPU",
        25 => "SIGXFSZ",
        26 => "SIGVTALRM",
        27 => "SIGPROF",
        28 => "SIGWINCH",
        29 => "SIGIO",
        30 => "SIGPWR",
        31 => "SIGSYS",
        _ => return None,
    })
}

/// A signal reads as the shell's 128 + signal number convention, followed by
/// its name.
pub fn exit_code(output: &Output) -> String {
    if let Some(exit) = output.exit {
        return exit.to_string();
    }
    match output.signal.as_deref().and_then(signal_number) {
        Some(number) => format!("{} ({})", 128 + number, output.signal.as_deref().unwrap_or_default()),
        None => "unknown".to_string(),
    }
}

fn js_seconds(milliseconds: u64) -> String {
    let seconds = milliseconds as f64 / 1_000.0;
    if seconds.fract() == 0.0 {
        format!("{}", seconds as i64)
    } else {
        format!("{seconds}")
    }
}

/// `ShellResult.notice`.
pub fn notice(output: &Output, timeout_ms: Option<u64>) -> Option<String> {
    if let Some(killed) = &output.killed {
        return Some(killed.clone());
    }
    if output.timeout {
        let after = match timeout_ms {
            Some(ms) if ms > 0 => format!(" after {} seconds", js_seconds(ms)),
            _ => String::new(),
        };
        return Some(format!(
            "Command timed out{after}. If it needs longer and isn't waiting for input, rerun with a larger timeout.\nExit code: {}",
            exit_code(output)
        ));
    }
    if output.signal.is_some() || matches!(output.exit, Some(exit) if exit != 0) {
        return Some(format!("Exit code: {}", exit_code(output)));
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Interrupted {
    pub output: String,
    pub notice: String,
    pub message: String,
}

/// `ShellResult.interrupted`: the output so far, where the full output is,
/// and the shell ID, even when the output fits.
pub fn interrupted(info: &ShellInfo, capture: Option<&Capture>) -> Interrupted {
    let stopping = if info.status == ShellStatus::Running {
        "; it is still being stopped"
    } else {
        ""
    };
    let stopped = format!("Command interrupted by the user (shell ID: {}){stopping}.", info.id);
    let (output, notice) = match capture {
        None => (UNAVAILABLE_OUTPUT.to_string(), stopped),
        Some(capture) if capture.truncated => (capture.output.clone(), stopped),
        Some(capture) if capture.output.is_empty() => (
            String::new(),
            format!("[no output; output file: {}]\n\n{stopped}", info.file),
        ),
        Some(capture) => (
            capture.output.strip_suffix('\n').unwrap_or(&capture.output).to_string(),
            format!("[full output saved to {}]\n\n{stopped}", info.file),
        ),
    };
    let message = if output.is_empty() {
        notice.clone()
    } else {
        format!("{output}\n\n{notice}")
    };
    Interrupted { output, notice, message }
}

/// `backgroundInstruction(wait)`.
pub fn background_instruction(wait: bool) -> &'static str {
    if wait {
        BACKGROUND_INSTRUCTION_WAIT
    } else {
        BACKGROUND_INSTRUCTION
    }
}

/// `backgroundText(info, timeout)`.
pub fn background_text(info: &ShellInfo, timeout_ms: Option<u64>) -> String {
    let mut lines = vec![format!("Command moved to the background (shell ID: {}).", info.id)];
    if let Some(pid) = info.pid {
        lines.push(format!("PID: {pid}"));
    }
    lines.push(format!("Output is streaming to: {}", info.file));
    if let Some(timeout_ms) = timeout_ms {
        lines.push(String::new());
        lines.push(format!(
            "The command did not finish within its timeout of {} seconds and was moved to the background. Do not start another copy while it is running.",
            js_seconds(timeout_ms)
        ));
    }
    lines.join("\n")
}

/// `resultMessages(output, wait, timeout)`.
pub fn result_messages(output: &Output, wait: bool, timeout_ms: Option<u64>) -> Vec<String> {
    let first = if output.output.is_empty() {
        no_output(output.exit)
    } else {
        output.output.clone()
    };
    let notice = if output.running {
        background_instruction(wait).to_string()
    } else {
        notice(output, timeout_ms).unwrap_or_default()
    };
    if notice.is_empty() {
        vec![first]
    } else {
        vec![first, notice]
    }
}

// ---------------------------------------------------------------------------
// Output bounding (`tool-output.ts`)
// ---------------------------------------------------------------------------

/// `countLines`: how many lines `bytes` has, not counting an empty one after
/// a final line break.
pub fn count_lines(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    let mut count = 1;
    for (index, byte) in bytes.iter().enumerate() {
        if *byte == b'\n' && index < bytes.len() - 1 {
            count += 1;
        }
    }
    count
}

/// `newlinesIn`.
pub fn newlines_in(bytes: &[u8]) -> usize {
    bytes.iter().filter(|byte| **byte == b'\n').count()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitCharacter {
    pub start: usize,
    pub end: Option<usize>,
}

fn valid_utf8_prefix(bytes: &[u8]) -> bool {
    let Some(&lead) = bytes.first() else {
        return true;
    };
    if !(0xc2..=0xf4).contains(&lead) {
        return false;
    }
    let width = if lead < 0xe0 {
        2
    } else if lead < 0xf0 {
        3
    } else {
        4
    };
    if bytes.len() >= width {
        return false;
    }
    for (index, byte) in bytes.iter().enumerate().skip(1) {
        if (byte & 0xc0) != 0x80 {
            return false;
        }
        if index == 1 {
            match lead {
                0xe0 if *byte < 0xa0 => return false,
                0xed if *byte > 0x9f => return false,
                0xf0 if *byte < 0x90 => return false,
                0xf4 if *byte > 0x8f => return false,
                _ => {}
            }
        }
    }
    true
}

/// `splitCharacter`: find a UTF-8 character crossing this byte offset. A valid
/// prefix at a live EOF has no end yet.
pub fn split_character(bytes: &[u8], cut: usize, running: bool) -> Option<SplitCharacter> {
    if cut == 0 {
        return None;
    }
    let lower = cut.saturating_sub(3);
    let mut start = cut - 1;
    loop {
        let lead = bytes[start];
        if (lead & 0xc0) != 0x80 {
            if !(0xc2..=0xf4).contains(&lead) {
                return None;
            }
            let width = if lead < 0xe0 {
                2
            } else if lead < 0xf0 {
                3
            } else {
                4
            };
            let end = start + width;
            if end > cut {
                if end <= bytes.len() {
                    return if std::str::from_utf8(&bytes[start..end]).is_ok() {
                        Some(SplitCharacter { start, end: Some(end) })
                    } else {
                        None
                    };
                }
                if running && valid_utf8_prefix(&bytes[start..]) {
                    return Some(SplitCharacter { start, end: None });
                }
                return None;
            }
        }
        if start == lower {
            return None;
        }
        start -= 1;
    }
}

/// `formatSize`.
pub fn format_size(bytes: usize) -> String {
    let kb = bytes as f64 / 1024.0;
    if kb < 1.0 {
        if bytes == 1 {
            "1 byte".to_string()
        } else {
            format!("{bytes} bytes")
        }
    } else if kb > 1024.0 {
        format!("{:.1} MB", kb / 1024.0)
    } else {
        format!("{} KB", kb.round() as i64)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeepEnds {
    pub start: Vec<u8>,
    pub end: Vec<u8>,
    pub end_cuts_line: bool,
    pub cut: usize,
}

fn find_newline(bytes: &[u8], from: usize) -> Option<usize> {
    if from >= bytes.len() {
        return None;
    }
    bytes[from..].iter().position(|byte| *byte == b'\n').map(|index| index + from)
}

// Where the kept start of an output ends: after its first `count` lines,
// within `limit` bytes of `bytes`.
fn start_end(bytes: &[u8], limit: usize, count: usize, whole: bool, tail_start: usize) -> usize {
    let bound = limit.min(bytes.len());
    if bound == 0 {
        return 0;
    }
    let mut end = 0usize;
    for _ in 0..count {
        let next = find_newline(bytes, end);
        match next {
            Some(next) if next < bound => {
                end = next + 1;
            }
            _ => {
                if whole {
                    return bound;
                }
                if bytes.get(bound) == Some(&b'\n') && bound + 1 < tail_start {
                    return bound + 1;
                }
                let line_end = bytes[..bound]
                    .iter()
                    .rposition(|byte| *byte == b'\n')
                    .map(|index| index + 1)
                    .unwrap_or(0);
                if line_end * 2 > bound {
                    return line_end;
                }
                if bound >= 1 && bytes[bound - 1] == b'\r' && bytes.get(bound) == Some(&b'\n') {
                    return bound - 1;
                }
                return split_character(bytes, bound, false).map(|split| split.start).unwrap_or(bound);
            }
        }
    }
    end
}

// Where the kept end of an output starts, at `from` or later in `bytes`:
// before its last `count` lines.
fn end_start(bytes: &[u8], from: usize, count: usize) -> usize {
    let min_from = from.min(bytes.len());
    if count == 0 || min_from >= bytes.len() {
        return bytes.len();
    }
    let mut start = bytes.len() - usize::from(bytes.last() == Some(&b'\n'));
    for _ in 0..count {
        let previous = if start > 0 {
            bytes[..start]
                .iter()
                .rposition(|byte| *byte == b'\n')
                .map(|index| index as isize)
                .unwrap_or(-1)
        } else {
            -1
        };
        if previous < min_from as isize - 1 {
            if min_from == 0 || bytes[min_from - 1] == b'\n' {
                return min_from;
            }
            let line_start = find_newline(bytes, min_from).map(|index| index + 1).unwrap_or(0);
            if line_start > 0
                && line_start < bytes.len()
                && (line_start - min_from) * 2 < bytes.len() - min_from
            {
                return line_start;
            }
            return split_character(bytes, min_from, false)
                .and_then(|split| split.end)
                .unwrap_or(min_from);
        }
        start = previous as usize;
    }
    start + 1
}

/// `keepEnds`: the start and end of an output too long for the limits, each
/// up to half of both. `head` holds its first bytes and `tail` its last ones
/// from `tail_from`.
pub fn keep_ends(
    head: &[u8],
    tail: &[u8],
    tail_from: usize,
    size: usize,
    max_bytes: usize,
    max_lines: usize,
) -> KeepEnds {
    let head_size = size.min(max_bytes.div_ceil(2));
    let tail_start = size.saturating_sub(max_bytes / 2);
    let start_len = start_end(head, head_size, max_lines.div_ceil(2), head_size == size, tail_start);
    let from = end_start(tail, tail_start.saturating_sub(tail_from), max_lines / 2);
    let end = if from >= tail.len() { Vec::new() } else { tail[from..].to_vec() };
    let end_cuts_line =
        !end.is_empty() && tail_from + from > 0 && (from == 0 || tail[from - 1] != b'\n');
    let cut = size
        .saturating_sub(start_len.min(head.len()))
        .saturating_sub(end.len());
    KeepEnds { start: head[..start_len.min(head.len())].to_vec(), end, end_cuts_line, cut }
}

/// `cutNote`: `[lines 1001-2000 of 3000 cut (10 KB); …]`, `part of …` when a
/// cut falls inside a line, or only the size when the line count is unknown.
pub fn cut_note(ends: &KeepEnds, total: Option<usize>, saved: &str) -> String {
    let size = format_size(ends.cut);
    let Some(total) = total else {
        return format!("[{size} cut; {saved}]");
    };
    let first = newlines_in(&ends.start) + 1;
    let end_lines =
        newlines_in(&ends.end) + usize::from(!ends.end.is_empty() && ends.end.last() != Some(&b'\n'));
    let last = total - end_lines + usize::from(ends.end_cuts_line);
    let partly = (!ends.start.is_empty() && ends.start.last() != Some(&b'\n')) || ends.end_cuts_line;
    let range = if first == last {
        format!("line {first}")
    } else {
        format!("lines {first}-{last}")
    };
    format!("[{}{range} of {total} cut ({size}); {saved}]", if partly { "part of " } else { "" })
}

fn strip_trailing_line_break(text: &str) -> String {
    if let Some(rest) = text.strip_suffix("\r\n") {
        rest.to_string()
    } else if let Some(rest) = text.strip_suffix('\n') {
        rest.to_string()
    } else {
        text.to_string()
    }
}

// ---------------------------------------------------------------------------
// Capturing a command's output file
// ---------------------------------------------------------------------------

fn read_range(path: &Path, start: usize, len: usize) -> Vec<u8> {
    use std::io::{Read, Seek, SeekFrom};
    if len == 0 {
        return Vec::new();
    }
    let Ok(mut file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    if file.seek(SeekFrom::Start(start as u64)).is_err() {
        return Vec::new();
    }
    let mut buf = vec![0u8; len];
    let mut read = 0usize;
    while read < len {
        match file.read(&mut buf[read..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => read += n,
        }
    }
    buf.truncate(read);
    buf
}

fn count_newlines_file(path: &Path, size: usize) -> usize {
    use std::io::Read;
    const COUNT_NEWLINES_LIMIT: usize = 16 * 1024 * 1024;
    let Ok(mut file) = std::fs::File::open(path) else {
        return 0;
    };
    let mut remaining = size.min(COUNT_NEWLINES_LIMIT);
    let mut buf = [0u8; 8192];
    let mut newlines = 0usize;
    while remaining > 0 {
        let want = remaining.min(buf.len());
        match file.read(&mut buf[..want]) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                newlines += buf[..n].iter().filter(|byte| **byte == b'\n').count();
                remaining -= n;
            }
        }
    }
    newlines
}

fn stopped_early_text(write_error: Option<&str>, file_display: &str) -> String {
    match write_error {
        Some(error) => format!("\n\n[output file {file_display} stopped early: {error}]"),
        None => String::new(),
    }
}

/// `Shell.result`'s capture: whole output when it fits the line and byte
/// limits, otherwise the start and end around the cut note.
#[allow(clippy::too_many_arguments)]
pub fn read_capture(
    path: &Path,
    file_display: &str,
    written: usize,
    newlines: Option<usize>,
    running: bool,
    write_error: Option<&str>,
    max_bytes: usize,
    max_lines: usize,
) -> Capture {
    // Output within the byte limit is read once; longer output only at its two ends.
    let all = if written <= max_bytes + 3 { std::fs::read(path).ok() } else { None };
    // A running command can stop mid-character; the rest of it is still to come, so leave it out.
    let size = if running {
        let ending = match &all {
            Some(all) => all.clone(),
            None => read_range(path, written.saturating_sub(4), written.min(4)),
        };
        let trimmed = split_character(&ending, ending.len(), true)
            .map(|split| split.start)
            .unwrap_or(ending.len());
        written.saturating_sub(ending.len()) + trimmed
    } else {
        written
    };
    let whole: Option<&[u8]> = match &all {
        Some(all) if size <= max_bytes => Some(&all[..size.min(all.len())]),
        _ => None,
    };
    let stopped_early = stopped_early_text(write_error, file_display);
    if let Some(whole) = whole {
        let lines = newlines_in(whole) + usize::from(whole.last().is_some_and(|byte| *byte != b'\n'));
        if lines <= max_lines {
            let raw = String::from_utf8_lossy(whole).into_owned();
            // One blank line before the notice, whether or not the output ended with a newline.
            let shown = if !stopped_early.is_empty() && raw.ends_with('\n') {
                raw[..raw.len() - 1].to_string()
            } else {
                raw
            };
            let output = if shown.is_empty() {
                stopped_early.trim_start().to_string()
            } else {
                format!("{shown}{stopped_early}")
            };
            return Capture { output, truncated: false, killed: None };
        }
    }
    let newlines = newlines.unwrap_or_else(|| match &all {
        Some(all) => newlines_in(all),
        None => count_newlines_file(path, size),
    });
    // Each end is read with up to 3 bytes more, to cut on whole characters and
    // see the line breaks next to the cut.
    let tail_from = size.saturating_sub(max_bytes / 2 + 3);
    let (head, tail): (Vec<u8>, Vec<u8>) = match &all {
        Some(all) => {
            let head = all[..all.len().min(size)].to_vec();
            let tail = all[tail_from.min(all.len())..].to_vec();
            (head, tail)
        }
        None => (
            read_range(path, 0, size.min(max_bytes.div_ceil(2) + 3)),
            read_range(path, tail_from, size - tail_from),
        ),
    };
    let ends = keep_ends(&head, &tail, tail_from, size, max_bytes, max_lines);
    let total = if size > 0 && tail.is_empty() {
        None
    } else {
        Some(newlines + usize::from(tail.last().is_some_and(|byte| *byte != b'\n')))
    };
    let saved = format!("full output saved to {file_display}");
    let start_text = String::from_utf8_lossy(&ends.start).into_owned();
    let end_text = String::from_utf8_lossy(&ends.end).into_owned();
    let note = cut_note(&ends, total, &saved);
    let output = [start_text, note, end_text]
        .into_iter()
        .filter(|part| !part.is_empty())
        .map(|part| strip_trailing_line_break(&part))
        .collect::<Vec<_>>()
        .join("\n\n")
        + &stopped_early;
    Capture { output, truncated: true, killed: None }
}

// ---------------------------------------------------------------------------
// Running a command
// ---------------------------------------------------------------------------

fn now_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

/// `Shell.ID.ascending`: `sh_` + 12 lower-case hex digits.
fn shell_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let millis = now_ms() as u64;
    let counter = COUNTER.fetch_add(1, Ordering::SeqCst);
    let value = millis.wrapping_mul(0x1000).wrapping_add(counter & 0xfff) & 0xffff_ffff_ffff;
    format!("sh_{value:012x}")
}

struct StreamState {
    file: std::fs::File,
    bytes: usize,
    newlines: usize,
    write_error: Option<String>,
}

/// A command that has been started and is streaming its output to a file.
struct Running {
    id: String,
    file: PathBuf,
    relative: String,
    child: tokio::process::Child,
    state: Arc<tokio::sync::Mutex<StreamState>>,
    readers: Vec<tokio::task::JoinHandle<()>>,
}

async fn read_into<R: AsyncRead + Unpin + Send + 'static>(
    mut reader: R,
    state: Arc<tokio::sync::Mutex<StreamState>>,
) {
    use std::io::Write;
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let mut guard = state.lock().await;
                if guard.write_error.is_some() {
                    continue;
                }
                match guard.file.write_all(&buf[..n]) {
                    Ok(()) => {
                        guard.bytes += n;
                        guard.newlines += buf[..n].iter().filter(|byte| **byte == b'\n').count();
                    }
                    Err(error) => guard.write_error = Some(error.to_string()),
                }
            }
        }
    }
}

async fn spawn(
    shell: &str,
    argv: &[String],
    cwd: &Path,
    workspace: &Path,
    session_id: Option<&str>,
) -> Result<Running, ToolError> {
    let directory = workspace.join(OUTPUT_DIR);
    std::fs::create_dir_all(&directory).map_err(|error| {
        ToolError::Message(format!("could not prepare command output folder: {error}"))
    })?;
    let id = shell_id();
    let name = format!("{id}.out");
    let file = directory.join(&name);
    let relative = format!("{OUTPUT_DIR}/{name}");
    let handle = std::fs::File::create(&file)
        .map_err(|error| ToolError::Message(format!("could not create command output file: {error}")))?;
    let state = Arc::new(tokio::sync::Mutex::new(StreamState {
        file: handle,
        bytes: 0,
        newlines: 0,
        write_error: None,
    }));

    let mut command = Command::new(shell);
    command
        .args(argv)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    command.creation_flags(CREATE_NO_WINDOW);
    #[cfg(unix)]
    command.process_group(0);
    for (key, value) in NON_INTERACTIVE_ENV {
        command.env(key, value);
    }
    command.env("AGENT", "1").env("OPENCODE", "1");
    if std::env::var_os("AI_AGENT").map_or(true, |value| value.is_empty()) {
        command.env("AI_AGENT", "opencode");
    }
    if let Some(session_id) = session_id {
        command.env("OPENCODE_SESSION_ID", session_id);
    }
    let mut child = command
        .spawn()
        .map_err(|error| ToolError::Message(format!("Unable to execute command: {error}")))?;
    let mut readers = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        readers.push(tokio::spawn(read_into(stdout, state.clone())));
    }
    if let Some(stderr) = child.stderr.take() {
        readers.push(tokio::spawn(read_into(stderr, state.clone())));
    }
    Ok(Running { id, file, relative, child, state, readers })
}

/// Stop the command and the children it spawned, returning its exit status.
async fn stop_tree(child: &mut tokio::process::Child) -> Option<std::process::ExitStatus> {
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
    child.wait().await.ok()
}

enum WaitEnd {
    Exited(Option<std::process::ExitStatus>),
    TimedOut,
    Cancelled(Option<std::process::ExitStatus>),
}

async fn wait_foreground(running: &mut Running, timeout_ms: u64, cancel: &CancellationToken) -> WaitEnd {
    let sleep = tokio::time::sleep(Duration::from_millis(timeout_ms.max(1)));
    tokio::pin!(sleep);
    tokio::select! {
        biased;
        _ = cancel.cancelled() => WaitEnd::Cancelled(stop_tree(&mut running.child).await),
        _ = &mut sleep => WaitEnd::TimedOut,
        waited = running.child.wait() => WaitEnd::Exited(waited.ok()),
    }
}

enum DetachedEnd {
    Exited(Option<std::process::ExitStatus>),
    TimedOut(Option<std::process::ExitStatus>),
    Cancelled(Option<std::process::ExitStatus>),
}

async fn wait_detached(
    running: &mut Running,
    stop_after: Option<Duration>,
    cancel: &CancellationToken,
) -> DetachedEnd {
    let timer = async {
        match stop_after {
            Some(duration) => tokio::time::sleep(duration).await,
            None => std::future::pending::<()>().await,
        }
    };
    tokio::pin!(timer);
    tokio::select! {
        biased;
        _ = cancel.cancelled() => DetachedEnd::Cancelled(stop_tree(&mut running.child).await),
        _ = &mut timer => DetachedEnd::TimedOut(stop_tree(&mut running.child).await),
        waited = running.child.wait() => DetachedEnd::Exited(waited.ok()),
    }
}

/// Finish the readers and read what the command printed.
async fn collect_capture(running: &mut Running, still_running: bool) -> Capture {
    let readers = std::mem::take(&mut running.readers);
    for reader in readers {
        let mut reader = reader;
        if tokio::time::timeout(Duration::from_secs(2), &mut reader).await.is_err() {
            reader.abort();
        }
    }
    let (written, newlines, write_error) = {
        use std::io::Write;
        let mut guard = running.state.lock().await;
        let _ = guard.file.flush();
        let write_error = guard.write_error.clone();
        (
            guard.bytes,
            if write_error.is_none() { Some(guard.newlines) } else { None },
            write_error,
        )
    };
    let file_display = running.file.to_string_lossy().into_owned();
    read_capture(
        &running.file,
        &file_display,
        written,
        newlines,
        still_running,
        write_error.as_deref(),
        MAX_BYTES,
        MAX_LINES,
    )
}

fn exit_details(status: Option<std::process::ExitStatus>) -> (Option<i32>, Option<String>) {
    let Some(status) = status else {
        return (None, None);
    };
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return (None, signal_name(signal).map(str::to_string));
        }
    }
    (status.code(), None)
}

fn completed_summary(command: &str, output: &Output) -> String {
    let clipped = jynuu_core::json::clip(command, 120);
    if output.timeout {
        return format!("`{clipped}` timed out");
    }
    match (output.exit, output.signal.as_deref()) {
        (Some(0), _) => format!("Ran `{clipped}`"),
        (Some(code), _) => format!("`{clipped}` exited with code {code}"),
        (None, Some(signal)) => format!("`{clipped}` was terminated by {signal}"),
        _ => format!("Ran `{clipped}`"),
    }
}

async fn finish_background(
    running: &mut Running,
    end: DetachedEnd,
    command: &str,
    timeout_ms: u64,
) -> BackgroundOutcome {
    let clipped = jynuu_core::json::clip(command, 120);
    match end {
        DetachedEnd::Cancelled(_) => {
            let _ = collect_capture(running, false).await;
            BackgroundOutcome {
                status: BackgroundStatus::Cancelled,
                exit_code: None,
                output: "Cancelled".to_string(),
                summary: format!("`{clipped}` was cancelled"),
            }
        }
        DetachedEnd::TimedOut(status) | DetachedEnd::Exited(status) => {
            let timed_out = matches!(end, DetachedEnd::TimedOut(_));
            let capture = collect_capture(running, false).await;
            let (exit, signal) = exit_details(status);
            let output = Output {
                output: capture.output,
                truncated: capture.truncated,
                exit,
                signal,
                timeout: timed_out,
                killed: None,
                running: false,
            };
            let text = result_messages(&output, false, Some(timeout_ms)).join("\n\n");
            let (status, summary) = if timed_out {
                (BackgroundStatus::Failed, format!("`{clipped}` timed out in the background"))
            } else {
                match exit {
                    Some(0) => (BackgroundStatus::Completed, format!("`{clipped}` completed in the background")),
                    Some(code) => (
                        BackgroundStatus::Failed,
                        format!("`{clipped}` failed in the background (exit code {code})"),
                    ),
                    None => (BackgroundStatus::Failed, format!("`{clipped}` was terminated by a signal")),
                }
            };
            BackgroundOutcome { status, exit_code: exit, output: text, summary }
        }
    }
}

/// Hand a running command to the background registry and spawn the detached
/// waiter that settles it. `stop_after` stops the command when the background
/// call carried its own timeout.
fn hand_to_background(
    mut running: Running,
    command: String,
    workspace: PathBuf,
    session_id: Option<String>,
    background: Arc<BackgroundCommands>,
    stop_after: Option<Duration>,
    timeout_ms: u64,
) -> BackgroundJob {
    let cancel = CancellationToken::new();
    let job = background.start(BackgroundStart {
        id: running.id.clone(),
        command: command.clone(),
        workspace,
        session_id,
        output_path: running.relative.clone(),
        cancel: cancel.clone(),
    });
    let id = job.id.clone();
    tokio::spawn(async move {
        let end = wait_detached(&mut running, stop_after, &cancel).await;
        let outcome = finish_background(&mut running, end, &command, timeout_ms).await;
        background.finish(&id, outcome);
    });
    job
}

// ---------------------------------------------------------------------------
// The tool
// ---------------------------------------------------------------------------

pub struct ShellTool;

#[async_trait]
impl Tool for ShellTool {
    fn name(&self) -> &'static str {
        NAME
    }

    fn description(&self) -> &'static str {
        tool_description()
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command string to execute"},
                "workdir": {
                    "type": "string",
                    "description": "Working directory to execute the command in. Defaults to the current working directory. When possible, avoid changing directories in the command and set the working directory here instead."
                },
                "timeout": {
                    "type": "integer",
                    "minimum": 0,
                    "description": format!(
                        "Optional timeout in milliseconds. The foreground wait defaults to {DEFAULT_TIMEOUT_MS} and is capped at {MAX_TIMEOUT_MS} (10 minutes). After that, the command moves to the background and you will be notified when it finishes. With background: true, an explicit timeout stops the command."
                    )
                },
                "background": {"type": "boolean", "description": BACKGROUND_PARAMETER_WAIT}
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
        let command = args
            .get("command")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolError::Message("shell requires a `command` argument".to_string()))?
            .to_string();
        let requested_timeout = match args.get("timeout") {
            None | Some(Value::Null) => None,
            Some(value) => match value.as_u64() {
                Some(milliseconds) => Some(milliseconds),
                None => {
                    return Err(ToolError::Message(
                        "Timeout must be a non-negative integer".to_string(),
                    ))
                }
            },
        };
        let background = arg_bool(&args, "background");

        let workspace = sandbox::absolute(&ctx.workspace);
        let workdir = match args.get("workdir").and_then(Value::as_str) {
            Some(raw) => sandbox::resolve_workspace(&workspace, raw)?,
            None => sandbox::normalize(&workspace),
        };
        match std::fs::metadata(&workdir) {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => {
                return Err(ToolError::Message(format!(
                    "Working directory is not a directory: {}",
                    workdir.display()
                )))
            }
            Err(_) => {
                return Err(ToolError::Message(format!(
                    "Working directory does not exist: {}",
                    workdir.display()
                )))
            }
        }
        if ctx.cancel.is_cancelled() {
            return Err(ToolError::Message(
                "Command interrupted by the user before it started.".to_string(),
            ));
        }

        let shell = select_shell();
        let argv = shell_args(&shell, &command);
        // A background command's timeout stops it; a foreground timeout moves
        // the command to the background instead. A timeout of 0 falls back to
        // the foreground default.
        let timeout_ms = if background {
            requested_timeout.unwrap_or(0)
        } else {
            let requested = requested_timeout.unwrap_or(0);
            let effective = if requested == 0 { DEFAULT_TIMEOUT_MS } else { requested };
            effective.min(MAX_TIMEOUT_MS)
        };
        let mut running = spawn(&shell, &argv, &workdir, &workspace, ctx.session_id.as_deref()).await?;
        let info = ShellInfo {
            id: running.id.clone(),
            status: ShellStatus::Running,
            command: command.clone(),
            cwd: workdir.to_string_lossy().into_owned(),
            shell,
            file: running.file.to_string_lossy().into_owned(),
            pid: running.child.id(),
            exit: None,
            signal: None,
            started_ms: now_ms(),
            completed_ms: None,
        };

        if background {
            let stop_after = if timeout_ms > 0 { Some(Duration::from_millis(timeout_ms)) } else { None };
            let job = hand_to_background(
                running,
                command.clone(),
                workspace,
                ctx.session_id.clone(),
                ctx.background.clone(),
                stop_after,
                timeout_ms,
            );
            let content = [
                background_text(&info, None),
                background_instruction(true).to_string(),
            ]
            .join("\n\n");
            let summary = format!("Command moved to the background (shell ID: {})", job.id);
            return Ok(ToolOutput::text(summary, content));
        }

        match wait_foreground(&mut running, timeout_ms, &ctx.cancel).await {
            WaitEnd::Cancelled(status) => {
                let capture = collect_capture(&mut running, false).await;
                let mut stopped_info = info;
                stopped_info.status = ShellStatus::Killed;
                stopped_info.completed_ms = Some(now_ms());
                let (exit, signal) = exit_details(status);
                stopped_info.exit = exit;
                stopped_info.signal = signal;
                let stopped = interrupted(&stopped_info, Some(&capture));
                Err(ToolError::Message(stopped.message))
            }
            WaitEnd::TimedOut => {
                let job = hand_to_background(
                    running,
                    command.clone(),
                    workspace,
                    ctx.session_id.clone(),
                    ctx.background.clone(),
                    None,
                    timeout_ms,
                );
                let content = [
                    background_text(&info, Some(timeout_ms)),
                    background_instruction(true).to_string(),
                ]
                .join("\n\n");
                let summary = format!("Command moved to the background (shell ID: {})", job.id);
                Ok(ToolOutput::text(summary, content))
            }
            WaitEnd::Exited(status) => {
                let capture = collect_capture(&mut running, false).await;
                let (exit, signal) = exit_details(status);
                let output = Output {
                    output: capture.output.clone(),
                    truncated: capture.truncated,
                    exit,
                    signal,
                    timeout: false,
                    killed: None,
                    running: false,
                };
                if !capture.truncated {
                    let _ = std::fs::remove_file(&running.file);
                }
                let content = result_messages(&output, true, Some(timeout_ms)).join("\n\n");
                let summary = completed_summary(&command, &output);
                Ok(ToolOutput::text(summary, content))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn workspace(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("opencode-shell-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn context(workspace: PathBuf) -> ToolContext {
        ToolContext {
            workspace,
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: Default::default(),
            background: BackgroundCommands::new(),
            session_id: Some("ses_shell_test".to_string()),
            cancel: CancellationToken::new(),
            transport: None,
        }
    }

    fn info(status: ShellStatus, id: &str, file: &str) -> ShellInfo {
        ShellInfo {
            id: id.to_string(),
            status,
            command: "work".to_string(),
            cwd: "/tmp".to_string(),
            shell: "/bin/sh".to_string(),
            file: file.to_string(),
            pid: Some(1),
            exit: None,
            signal: None,
            started_ms: 0,
            completed_ms: Some(1),
        }
    }

    fn hello_command() -> &'static str {
        if cfg!(windows) {
            "[Console]::Out.Write('hello')"
        } else {
            "printf hello"
        }
    }

    fn body_exit_command() -> &'static str {
        if cfg!(windows) {
            "[Console]::Out.Write('body'); Start-Sleep -Milliseconds 100; exit 7"
        } else {
            "printf body && exit 7"
        }
    }

    fn idle_command() -> &'static str {
        if cfg!(windows) {
            "Start-Sleep -Seconds 30"
        } else {
            "sleep 30"
        }
    }

    fn cancel_after(token: CancellationToken, milliseconds: u64) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(milliseconds)).await;
            token.cancel();
        })
    }

    async fn wait_for_job(background: &Arc<BackgroundCommands>, id: &str) -> BackgroundJob {
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        loop {
            let job = background
                .list()
                .into_iter()
                .find(|job| job.id == id)
                .expect("job exists");
            if job.status != BackgroundStatus::Running {
                return job;
            }
            assert!(std::time::Instant::now() < deadline, "job did not settle: {job:?}");
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    #[test]
    fn shell_names_and_args_match_the_ts_selection() {
        assert_eq!(shell_name("C:\\Program Files\\PowerShell\\7\\pwsh.exe"), "pwsh");
        assert_eq!(shell_name("/bin/bash"), "bash");
        assert_eq!(shell_name("C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"), "powershell");
        assert_eq!(shell_name("C:\\Windows\\System32\\cmd.exe"), "cmd");
        assert_eq!(
            shell_args("C:\\Program Files\\PowerShell\\7\\pwsh.exe", "echo hi"),
            vec!["-NoLogo", "-NoProfile", "-NonInteractive", "-Command", "echo hi"]
        );
        assert_eq!(
            shell_args("C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe", "echo hi"),
            vec!["-NoLogo", "-NoProfile", "-NonInteractive", "-Command", "echo hi"]
        );
        assert_eq!(shell_args("C:\\Windows\\System32\\cmd.exe", "echo hi"), vec!["/c", "echo hi"]);
        assert_eq!(shell_args("/bin/bash", "echo hi"), vec!["-c", "echo hi"]);
        assert_eq!(shell_args("/bin/zsh", "echo hi"), vec!["+o", "nomatch", "-c", "echo hi"]);
        assert_eq!(shell_args("/bin/sh", "echo hi"), vec!["-c", "echo hi"]);
    }

    #[test]
    fn description_matches_the_ts_text() {
        let text = description("bash");
        assert_eq!(
            text,
            format!(
                "Execute a shell command and return its output. Commands run on {} using bash. Quote file paths containing spaces or special characters. Prefer dedicated tools over shell commands when possible. When output is large, the full result is saved to a file and a truncated preview is returned. Rely on automatic truncation unless filtering the output is more useful. Commands still running after their timeout move to the background. Background commands return immediately, and you will be notified when they complete. The current session ID is available in the OPENCODE_SESSION_ID environment variable.",
                os_name()
            )
        );
        assert!(ShellTool.description().starts_with("Execute a shell command and return its output. Commands run on "));
        let selected = select_shell();
        assert!(!selected.is_empty());
        assert!(ShellTool.description().contains(&format!("using {}.", shell_name(&selected))));
    }

    #[test]
    fn schema_matches_the_ts_input() {
        let schema = ShellTool.schema();
        assert_eq!(schema["properties"]["command"]["type"], "string");
        assert_eq!(schema["properties"]["command"]["description"], "Shell command string to execute");
        assert_eq!(schema["properties"]["timeout"]["type"], "integer");
        assert_eq!(schema["properties"]["timeout"]["minimum"], 0);
        assert!(schema["properties"]["timeout"]["description"]
            .as_str()
            .unwrap()
            .contains("defaults to 120000 and is capped at 600000 (10 minutes)"));
        assert!(schema["properties"]["background"]["description"]
            .as_str()
            .unwrap()
            .starts_with("Run the command in the background and return immediately"));
        assert_eq!(schema["required"], json!(["command"]));
        assert_eq!(ShellTool.name(), "shell");
        assert_eq!(ShellTool.category(), ToolCategory::Command);
        assert!(ShellTool.requires_approval(&json!({"command": "echo hi"})));
    }

    #[test]
    fn format_size_matches_the_ts_rules() {
        assert_eq!(format_size(0), "0 bytes");
        assert_eq!(format_size(1), "1 byte");
        assert_eq!(format_size(512), "512 bytes");
        assert_eq!(format_size(1024), "1 KB");
        assert_eq!(format_size(5 * 1024), "5 KB");
        assert_eq!(format_size(1536 * 1024), "1.5 MB");
    }

    #[test]
    fn split_character_finds_multibyte_characters_at_the_cut() {
        assert_eq!(split_character(b"abc", 1, false), None);
        let euro = "a\u{20ac}b".as_bytes();
        assert_eq!(split_character(euro, 2, false), Some(SplitCharacter { start: 1, end: Some(4) }));
        assert_eq!(split_character(euro, 4, false), None);
        // A valid prefix at a live EOF has no end yet.
        assert_eq!(split_character(b"ab\xe2\x82", 4, true), Some(SplitCharacter { start: 2, end: None }));
        assert_eq!(split_character(b"ab\xe2\x82", 4, false), None);
        // An invalid sequence is not a character.
        assert_eq!(split_character(b"a\xe2\x28\xa1", 2, false), None);
    }

    fn truncate_for_test(text: &str, max_bytes: usize, max_lines: usize, saved: &str) -> (String, bool) {
        let bytes = text.as_bytes();
        let total = count_lines(bytes);
        if total <= max_lines && bytes.len() <= max_bytes {
            return (text.to_string(), false);
        }
        let ends = keep_ends(bytes, bytes, 0, bytes.len(), max_bytes, max_lines);
        let shown = [
            String::from_utf8_lossy(&ends.start).into_owned(),
            cut_note(&ends, Some(total), saved),
            String::from_utf8_lossy(&ends.end).into_owned(),
        ]
        .into_iter()
        .filter(|part| !part.is_empty())
        .map(|part| strip_trailing_line_break(&part))
        .collect::<Vec<_>>()
        .join("\n\n");
        (shown, true)
    }

    #[test]
    fn keeps_start_and_end_lines_around_one_cut_marker() {
        let lines: Vec<String> = (1..=100).map(|index| format!("line {index}")).collect();
        let full = lines.join("\n");
        let (shown, truncated) = truncate_for_test(&full, 100_000, 10, "full output saved to /tmp/out");
        assert!(truncated);
        let cut = lines[5..95].join("\n").len() + 1;
        assert_eq!(
            shown,
            [
                lines[..5].join("\n"),
                format!("[lines 6-95 of 100 cut ({cut} bytes); full output saved to /tmp/out]"),
                lines[95..].join("\n"),
            ]
            .join("\n\n")
        );
    }

    #[test]
    fn cuts_long_lines_on_utf8_boundaries() {
        let saved = "full output saved to /tmp/out";
        let (long, truncated) = truncate_for_test(&format!("{}{}", "a".repeat(3000), "b".repeat(3000)), 1_000, 100, saved);
        assert!(truncated);
        assert_eq!(
            long,
            format!("{}\n\n[part of line 1 of 1 cut (5 KB); {saved}]\n\n{}", "a".repeat(500), "b".repeat(500))
        );
        let (checks, _) = truncate_for_test(&"\u{2713}".repeat(1000), 1_000, 100, saved);
        assert_eq!(
            checks,
            format!(
                "{}\n\n[part of line 1 of 1 cut (2 KB); {saved}]\n\n{}",
                "\u{2713}".repeat(166),
                "\u{2713}".repeat(166)
            )
        );
        let (emoji, _) = truncate_for_test(&"\u{1f600}".repeat(1000), 1_000, 100, saved);
        assert_eq!(
            emoji,
            format!(
                "{}\n\n[part of line 1 of 1 cut (3 KB); {saved}]\n\n{}",
                "\u{1f600}".repeat(125),
                "\u{1f600}".repeat(125)
            )
        );
    }

    #[test]
    fn keeps_start_and_end_of_single_line_json_and_snaps_to_whole_lines() {
        let saved = "full output saved to /tmp/out";
        let items: Vec<String> = (0..500).map(|index| index.to_string()).collect();
        let text = format!("{{\"items\":[{}],\"ok\":true}}", items.join(","));
        let (shown, truncated) = truncate_for_test(&text, 1_000, 100, saved);
        assert!(truncated);
        assert!(shown.starts_with(&format!("{}\n\n[part of line 1 of 1 cut (", &text[..500])));
        assert!(shown.ends_with(&format!("\n\n{}", &text[text.len() - 500..])));
        assert!(shown.ends_with(",\"ok\":true}"));

        let snapped = format!("{}\n{}\n{}", "a".repeat(300), "x".repeat(5000), "b".repeat(300));
        let (shown, _) = truncate_for_test(&snapped, 1_000, 100, saved);
        assert_eq!(
            shown,
            format!("{}\n\n[line 2 of 3 cut (5 KB); {saved}]\n\n{}", "a".repeat(300), "b".repeat(300))
        );
    }

    #[test]
    fn handles_very_small_limits_cleanly() {
        let saved = "full output saved to /tmp/out";
        let (zero, _) = truncate_for_test("secret", 1_000, 0, saved);
        assert_eq!(zero, format!("[line 1 of 1 cut (6 bytes); {saved}]"));
        let (one, _) = truncate_for_test("one\ntwo\nthree", 1_000, 1, saved);
        assert_eq!(one, format!("one\n\n[lines 2-3 of 3 cut (9 bytes); {saved}]"));
        let (two, _) = truncate_for_test("one\ntwo\nthree", 1_000, 2, saved);
        assert_eq!(two, format!("one\n\n[line 2 of 3 cut (4 bytes); {saved}]\n\nthree"));
        let (tiny, _) = truncate_for_test(&"a".repeat(200), 20, 100, saved);
        assert_eq!(
            tiny,
            format!("{}\n\n[part of line 1 of 1 cut (180 bytes); {saved}]\n\n{}", "a".repeat(10), "a".repeat(10))
        );
        let (zero_bytes, _) = truncate_for_test("secret", 0, 100, saved);
        assert_eq!(zero_bytes, format!("[line 1 of 1 cut (6 bytes); {saved}]"));
    }

    #[test]
    fn handles_crlf_blank_lines_and_trailing_newlines() {
        let saved = "full output saved to /tmp/out";
        let (crlf, _) = truncate_for_test("one\r\ntwo\r\nthree\r\nfour", 1_000, 2, saved);
        assert_eq!(crlf, format!("one\n\n[lines 2-3 of 4 cut (12 bytes); {saved}]\n\nfour"));
        let (blank, _) = truncate_for_test("a\n\n\nb", 1_000, 2, saved);
        assert_eq!(blank, format!("a\n\n[lines 2-3 of 4 cut (2 bytes); {saved}]\n\nb"));
        let (trailing, _) = truncate_for_test("one\ntwo\nthree\nfour\n", 1_000, 2, saved);
        assert_eq!(trailing, format!("one\n\n[lines 2-3 of 4 cut (10 bytes); {saved}]\n\nfour"));
        // A trailing newline is not another line.
        let (fits, truncated) = truncate_for_test("one\ntwo\n", 1_000, 2, saved);
        assert!(!truncated);
        assert_eq!(fits, "one\ntwo\n");
    }

    #[test]
    fn notice_words_status_as_an_exit_code() {
        let only_exit = |exit: Option<i32>| Output { exit, ..Output::default() };
        assert_eq!(notice(&only_exit(Some(0)), None), None);
        assert_eq!(notice(&only_exit(Some(7)), None).as_deref(), Some("Exit code: 7"));
        assert_eq!(notice(&only_exit(Some(143)), None).as_deref(), Some("Exit code: 143"));
        let only_signal = |signal: &str| Output { signal: Some(signal.to_string()), ..Output::default() };
        assert_eq!(notice(&only_signal("SIGTERM"), None).as_deref(), Some("Exit code: 143 (SIGTERM)"));
        assert_eq!(notice(&only_signal("SIGKILL"), None).as_deref(), Some("Exit code: 137 (SIGKILL)"));
        assert_eq!(notice(&only_signal("SIGNOPE"), None).as_deref(), Some("Exit code: unknown"));
        let timed_out = Output { signal: Some("SIGTERM".to_string()), timeout: true, ..Output::default() };
        assert_eq!(
            notice(&timed_out, Some(120_000)).as_deref(),
            Some(
                "Command timed out after 120 seconds. If it needs longer and isn't waiting for input, rerun with a larger timeout.\nExit code: 143 (SIGTERM)"
            )
        );
        let bare_timeout = Output { timeout: true, ..Output::default() };
        assert_eq!(
            notice(&bare_timeout, None).as_deref(),
            Some("Command timed out. If it needs longer and isn't waiting for input, rerun with a larger timeout.\nExit code: unknown")
        );
    }

    #[test]
    fn interrupted_matches_the_ts_reference_cases() {
        let file = "/tmp/sh_result.out";
        let killed = info(ShellStatus::Killed, "sh_result", file);
        let partial = Capture { output: "partial\n".to_string(), truncated: false, killed: None };
        assert_eq!(
            interrupted(&killed, Some(&partial)),
            Interrupted {
                output: "partial".to_string(),
                notice: format!("[full output saved to {file}]\n\nCommand interrupted by the user (shell ID: sh_result)."),
                message: format!(
                    "partial\n\n[full output saved to {file}]\n\nCommand interrupted by the user (shell ID: sh_result)."
                ),
            }
        );
        let tail = "tail\n\n[showing lines 9-10 of 10; full output saved to /tmp/sh_result.out]";
        let truncated = Capture { output: tail.to_string(), truncated: true, killed: None };
        assert_eq!(
            interrupted(&killed, Some(&truncated)),
            Interrupted {
                output: tail.to_string(),
                notice: "Command interrupted by the user (shell ID: sh_result).".to_string(),
                message: format!("{tail}\n\nCommand interrupted by the user (shell ID: sh_result)."),
            }
        );
        let running = info(ShellStatus::Running, "sh_result", file);
        let empty = Capture { output: String::new(), truncated: false, killed: None };
        let notice_text = format!(
            "[no output; output file: {file}]\n\nCommand interrupted by the user (shell ID: sh_result); it is still being stopped."
        );
        assert_eq!(
            interrupted(&running, Some(&empty)),
            Interrupted { output: String::new(), notice: notice_text.clone(), message: notice_text }
        );
    }

    #[test]
    fn output_and_result_messages_match_the_ts_shape() {
        let killed = info(ShellStatus::Killed, "sh_result", "/tmp/sh_result.out");
        let capture = Capture {
            output: "partial\n".to_string(),
            truncated: false,
            killed: Some("Command was killed: the process daemon stopped".to_string()),
        };
        let lost = output_of(&killed, Some(&capture));
        assert_eq!(notice(&lost, None).as_deref(), Some("Command was killed: the process daemon stopped"));
        let removed = output_of(&killed, None);
        assert_eq!(removed.output, UNAVAILABLE_OUTPUT);
        assert!(!removed.truncated);
        assert_eq!(notice(&removed, None), None);

        assert_eq!(no_output(Some(0)), "(no output, exit code 0)");
        assert_eq!(no_output(Some(7)), "(no output)");
        assert_eq!(no_output(None), "(no output)");

        let done = Output { output: "hello".to_string(), exit: Some(0), ..Output::default() };
        assert_eq!(result_messages(&done, true, Some(120_000)), vec!["hello".to_string()]);
        let failed = Output { output: "body".to_string(), exit: Some(7), ..Output::default() };
        assert_eq!(result_messages(&failed, true, Some(120_000)), vec!["body".to_string(), "Exit code: 7".to_string()]);
        let empty_ok = Output { exit: Some(0), ..Output::default() };
        assert_eq!(result_messages(&empty_ok, true, Some(120_000)), vec!["(no output, exit code 0)".to_string()]);
        let running = Output { output: "Command moved".to_string(), running: true, ..Output::default() };
        assert_eq!(
            result_messages(&running, true, None),
            vec!["Command moved".to_string(), background_instruction(true).to_string()]
        );
    }

    #[test]
    fn background_text_matches_the_ts_wording() {
        let running = info(ShellStatus::Running, "sh_abc", "/tmp/sh_abc.out");
        assert_eq!(
            background_text(&running, None),
            "Command moved to the background (shell ID: sh_abc).\nPID: 1\nOutput is streaming to: /tmp/sh_abc.out"
        );
        assert_eq!(
            background_text(&running, Some(10)),
            "Command moved to the background (shell ID: sh_abc).\nPID: 1\nOutput is streaming to: /tmp/sh_abc.out\n\nThe command did not finish within its timeout of 0.01 seconds and was moved to the background. Do not start another copy while it is running."
        );
        let mut without_pid = running.clone();
        without_pid.pid = None;
        assert_eq!(
            background_text(&without_pid, None),
            "Command moved to the background (shell ID: sh_abc).\nOutput is streaming to: /tmp/sh_abc.out"
        );
    }

    #[test]
    fn read_capture_reads_small_and_large_files() {
        let dir = workspace("capture");
        let small = dir.join("small.out");
        std::fs::write(&small, "hello\n").unwrap();
        let capture = read_capture(&small, "small.out", 6, Some(1), false, None, MAX_BYTES, MAX_LINES);
        assert_eq!(capture.output, "hello\n");
        assert!(!capture.truncated);

        let big = dir.join("big.out");
        let lines: Vec<String> = (1..=2500).map(|index| format!("line {index}")).collect();
        let text = format!("{}\n", lines.join("\n"));
        std::fs::write(&big, &text).unwrap();
        let capture = read_capture(&big, "big.out", text.len(), Some(2500), false, None, MAX_BYTES, MAX_LINES);
        assert!(capture.truncated);
        assert!(capture.output.starts_with("line 1\n"));
        assert!(capture.output.contains("line 1000\n\n[lines 1001-1500 of 2500 cut ("));
        assert!(capture.output.ends_with(&format!("; full output saved to big.out]\n\nline 1501\n{}", lines[1501..].join("\n"))));

        // A write error leaves the preview and names the file.
        let capture = read_capture(&small, "small.out", 6, Some(1), false, Some("disk full"), MAX_BYTES, MAX_LINES);
        assert_eq!(capture.output, "hello\n\n[output file small.out stopped early: disk full]");
    }

    #[tokio::test]
    async fn tool_runs_a_command_and_returns_its_output() {
        let ws = workspace("basic");
        let ctx = context(ws.clone());
        let result = ShellTool.execute(&ctx, json!({"command": hello_command()})).await.unwrap();
        assert_eq!(result.content, "hello");
        assert_eq!(result.summary, format!("Ran `{}`", hello_command()));
        // A short output's file is removed.
        let leftover: Vec<_> = std::fs::read_dir(ws.join(OUTPUT_DIR)).unwrap().collect();
        assert!(leftover.is_empty());
    }

    #[tokio::test]
    async fn tool_reports_exit_codes_and_stderr() {
        let ws = workspace("exit");
        let ctx = context(ws.clone());
        let failed = ShellTool.execute(&ctx, json!({"command": body_exit_command()})).await.unwrap();
        assert_eq!(failed.content, "body\n\nExit code: 7");
        assert_eq!(failed.summary, format!("`{}` exited with code 7", body_exit_command()));

        let no_output_command = if cfg!(windows) { "exit 0" } else { "true" };
        let empty = ShellTool.execute(&ctx, json!({"command": no_output_command})).await.unwrap();
        assert_eq!(empty.content, "(no output, exit code 0)");

        let stderr_command = if cfg!(windows) {
            "[Console]::Error.Write('stderr only')"
        } else {
            "printf 'stderr only' >&2"
        };
        let stderr = ShellTool.execute(&ctx, json!({"command": stderr_command})).await.unwrap();
        assert_eq!(stderr.content, "stderr only");
    }

    #[tokio::test]
    async fn tool_resolves_the_workdir_and_reports_missing_or_file() {
        let ws = workspace("workdir");
        std::fs::create_dir_all(ws.join("src")).unwrap();
        let ctx = context(ws.clone());
        let pwd_command = if cfg!(windows) { "(Get-Location).Path" } else { "pwd" };
        let result = ShellTool
            .execute(&ctx, json!({"command": pwd_command, "workdir": "src"}))
            .await
            .unwrap();
        let src = sandbox::resolve_workspace(&sandbox::absolute(&ws), "src").unwrap();
        assert!(result.content.to_lowercase().contains(&src.to_string_lossy().to_lowercase()), "{}", result.content);

        let missing = ShellTool
            .execute(&ctx, json!({"command": hello_command(), "workdir": "missing"}))
            .await
            .unwrap_err();
        assert_eq!(
            missing.to_string(),
            format!("Working directory does not exist: {}", ws.join("missing").display())
        );

        std::fs::write(ws.join("file.txt"), "x").unwrap();
        let file = ShellTool
            .execute(&ctx, json!({"command": hello_command(), "workdir": "file.txt"}))
            .await
            .unwrap_err();
        assert_eq!(
            file.to_string(),
            format!("Working directory is not a directory: {}", ws.join("file.txt").display())
        );
    }

    #[tokio::test]
    async fn tool_truncates_large_output_and_names_the_file() {
        let ws = workspace("truncate");
        let ctx = context(ws.clone());
        let command = if cfg!(windows) {
            "1..2500 | ForEach-Object { \"line $_\" }"
        } else {
            "seq 1 2500"
        };
        let result = ShellTool.execute(&ctx, json!({"command": command})).await.unwrap();
        assert!(result.content.starts_with("line 1"), "{}", result.content);
        assert!(
            result.content.contains("[lines 1001-1500 of 2500 cut ("),
            "{}",
            result.content
        );
        assert!(result.content.contains("; full output saved to "), "{}", result.content);
        let saved_line = result
            .content
            .lines()
            .find(|line| line.starts_with("[lines 1001-1500 of 2500 cut ("))
            .unwrap();
        let path = saved_line
            .rsplit_once("full output saved to ")
            .unwrap()
            .1
            .trim_end_matches(']');
        let full = std::fs::read_to_string(path).unwrap();
        assert_eq!(full.lines().count(), 2500);
        assert!(full.contains("line 2500"));
    }

    #[tokio::test]
    async fn tool_moves_a_foreground_timeout_to_the_background() {
        let ws = workspace("timeout");
        let ctx = context(ws.clone());
        let command = if cfg!(windows) {
            "Start-Sleep -Milliseconds 500; [Console]::Out.Write('late')"
        } else {
            "sleep 0.5; printf late"
        };
        let result = ShellTool.execute(&ctx, json!({"command": command, "timeout": 50})).await.unwrap();
        assert!(
            result
                .content
                .starts_with("Command moved to the background (shell ID: sh_"),
            "{}",
            result.content
        );
        assert!(
            result.content.contains(
                "The command did not finish within its timeout of 0.05 seconds and was moved to the background. Do not start another copy while it is running."
            ),
            "{}",
            result.content
        );
        assert!(result.content.ends_with(background_instruction(true)), "{}", result.content);
        let job = ctx.background.list().into_iter().next().expect("background job registered");
        assert_eq!(job.status, BackgroundStatus::Running);
        let finished = wait_for_job(&ctx.background, &job.id).await;
        assert_eq!(finished.status, BackgroundStatus::Completed, "{finished:?}");
        assert_eq!(finished.exit_code, Some(0));
        assert_eq!(finished.output.as_deref(), Some("late"));
    }

    #[tokio::test]
    async fn tool_background_true_returns_immediately_and_settles() {
        let ws = workspace("background");
        let ctx = context(ws.clone());
        let result = ShellTool
            .execute(&ctx, json!({"command": hello_command(), "background": true}))
            .await
            .unwrap();
        assert!(result.content.starts_with("Command moved to the background (shell ID: sh_"), "{}", result.content);
        assert!(result.content.contains("\nOutput is streaming to: "), "{}", result.content);
        assert!(result.content.ends_with(background_instruction(true)), "{}", result.content);
        let job = ctx.background.list().into_iter().next().expect("background job registered");
        let finished = wait_for_job(&ctx.background, &job.id).await;
        assert_eq!(finished.status, BackgroundStatus::Completed, "{finished:?}");
        assert_eq!(finished.exit_code, Some(0));
        assert_eq!(finished.output.as_deref(), Some("hello"));
    }

    #[tokio::test]
    async fn tool_background_with_timeout_stops_the_command() {
        let ws = workspace("background-timeout");
        let ctx = context(ws.clone());
        let result = ShellTool
            .execute(&ctx, json!({"command": idle_command(), "background": true, "timeout": 100}))
            .await
            .unwrap();
        assert!(result.content.starts_with("Command moved to the background (shell ID: sh_"), "{}", result.content);
        let job = ctx.background.list().into_iter().next().expect("background job registered");
        let finished = wait_for_job(&ctx.background, &job.id).await;
        assert_eq!(finished.status, BackgroundStatus::Failed, "{finished:?}");
        let output = finished.output.clone().unwrap_or_default();
        assert!(
            output.contains("Command timed out after 0.1 seconds. If it needs longer and isn't waiting for input, rerun with a larger timeout.\nExit code: "),
            "{output}"
        );
        assert!(output.starts_with("(no output)\n\n"), "{output}");
    }

    #[tokio::test]
    async fn tool_cancels_a_running_command_and_keeps_its_output() {
        let ws = workspace("cancel");
        let ctx = context(ws.clone());
        let command = if cfg!(windows) {
            "[Console]::Out.Write('first' + [char]10 + 'second' + [char]10); Start-Sleep -Seconds 30"
        } else {
            "printf 'first\\nsecond\\n'; sleep 30"
        };
        let _canceller = cancel_after(ctx.cancel.clone(), 1_000);
        let error = ShellTool
            .execute(&ctx, json!({"command": command}))
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(message.starts_with("first\nsecond\n\n[full output saved to "), "{message}");
        assert!(message.contains("]\n\nCommand interrupted by the user (shell ID: sh_"), "{message}");
        assert!(message.ends_with(")."), "{message}");
        let path = message
            .split("[full output saved to ")
            .nth(1)
            .unwrap()
            .split(']')
            .next()
            .unwrap();
        assert_eq!(std::fs::read_to_string(path).unwrap(), "first\nsecond\n");

        // An already-cancelled call does not start its command.
        let mut cancelled = context(ws.clone());
        cancelled.cancel = CancellationToken::new();
        cancelled.cancel.cancel();
        let marker = ws.join("started");
        let marker_command = if cfg!(windows) {
            "New-Item -ItemType File -Path started | Out-Null"
        } else {
            "echo started > started"
        };
        let error = ShellTool
            .execute(&cancelled, json!({"command": marker_command}))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "Command interrupted by the user before it started.");
        assert!(!marker.exists());
    }

    #[tokio::test]
    async fn tool_rejects_invalid_arguments() {
        let ws = workspace("invalid");
        let ctx = context(ws);
        let missing = ShellTool.execute(&ctx, json!({})).await.unwrap_err();
        assert_eq!(missing.to_string(), "shell requires a `command` argument");
        let negative = ShellTool
            .execute(&ctx, json!({"command": "echo hi", "timeout": -5}))
            .await
            .unwrap_err();
        assert_eq!(negative.to_string(), "Timeout must be a non-negative integer");
        let escape = ShellTool
            .execute(&ctx, json!({"command": "echo hi", "workdir": "../"}))
            .await
            .unwrap_err();
        assert_eq!(escape.to_string(), "path escapes the workspace: ../");
    }
}
