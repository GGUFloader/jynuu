//! The reducer. One WebSocket event in, one piece of UI state out.
//!
//! The rules are the ones `chatStore.ts` encoded, and they are not stylistic:
//!
//! * `progress_announce` is a *wait status*: live only, never a row.
//! * `progress_note` is the model narrating a step; `progress_notice` is the
//!   process describing itself. They render differently because they are
//!   different speakers.
//! * A note belongs to its step, not to the newest row: the wire delivers it
//!   before that step's own result row.
//! * `message_complete` folds the run into a finished message, plan and all.

use jynuu_protocol::{
    ContextUsage, DocumentRef, FileChange, MemoryEntry, ModeInfo, ModelStatus, OptionalContextNote, Plan,
    PresetInfo, ResourceReading, ServerEvent, SessionSummary, TaskView, ThinkingLevel, ToolInfo,
};
use leptos::prelude::*;

/// Wall clock in milliseconds. A native test has no `Date`, and the reducer
/// only needs a monotonic-enough stamp to measure a thought's duration.
fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        js_sys::Date::now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        0.0
    }
}

/// The raw outcome block a run used to append after the model's answer:
/// `Done: 6/6 (verified 1, unverified 5)`, task digests, contract and
/// verification lines. It is diagnostic, not conversation; the transcript
/// shows the model's own answer.
pub fn is_run_report(text: &str) -> bool {
    let first = text.trim_start().lines().next().unwrap_or("").trim();
    let Some(rest) = first.strip_prefix("Done: ") else {
        return false;
    };
    let mut parts = rest.splitn(2, ' ');
    let counts = parts.next().unwrap_or("");
    let tail = parts.next().unwrap_or("");
    !counts.is_empty()
        && counts.contains('/')
        && counts.chars().all(|c| c.is_ascii_digit() || c == '/')
        && tail.starts_with("(verified ")
}

/// Remove an appended run report from a stored reply. Only a report that
/// starts its own paragraph counts: a sentence that merely begins with
/// "Done: 3/4 (verified" mid-answer is left alone.
pub fn strip_run_report(text: &str) -> String {
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        let start = offset;
        offset += line.len();
        if !is_run_report(line) {
            continue;
        }
        if start == 0 {
            return String::new();
        }
        // Include the blank separator line(s) before the report.
        let bytes = text.as_bytes();
        let mut begin = start;
        let mut newlines = 0;
        while begin > 0 && bytes[begin - 1] == b'\n' && newlines < 2 {
            begin -= 1;
            newlines += 1;
        }
        if newlines >= 2 {
            return text[..begin].trim_end().to_string();
        }
        // Not preceded by a blank line: it is part of the answer's prose.
        return text.to_string();
    }
    text.to_string()
}

/// Parse a stored change row: `path (+N -M)`.
pub fn parse_change_row(content: &str) -> Option<(String, u32, u32)> {
    let text = content.trim();
    let open = text.rfind(" (+")?;
    let body = text.strip_suffix(')')?;
    let counts = body.get(open + 2..)?;
    let (added, removed) = counts.split_once(" -")?;
    let added = added.trim_start_matches('+').parse().ok()?;
    let removed = removed.parse().ok()?;
    Some((text[..open].to_string(), added, removed))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)] // ToolCall/ToolResult remain for the legacy ordered_rows tests.
pub enum RowKind {
    /// Live step-by-step feed from inside a long-running tool call.
    Activity,
    /// One tool part: it starts running, then its result lands in the same row.
    Tool,
    ToolCall,
    ToolResult,
    Note,
    Notice,
    Change,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ActivityLine {
    pub seq: u64,
    pub kind: String,
    pub text: String,
}

/// Step-by-step activity streamed from inside one tool call, kept on the tool's
/// timeline entry so the card never rebuilds and stays after the run finishes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ActivityFeed {
    pub tool: String,
    pub stage: String,
    pub done: usize,
    pub total: usize,
    pub lines: Vec<ActivityLine>,
    pub(crate) next_seq: u64,
    pub tail: String,
    pub tokens: usize,
    pub finished: bool,
    pub failed: bool,
}

impl ActivityFeed {
    fn push_line(&mut self, kind: &str, text: &str) {
        const MAX_LINES: usize = 360;
        self.lines.push(ActivityLine {
            seq: self.next_seq,
            kind: kind.to_string(),
            text: text.to_string(),
        });
        self.next_seq += 1;
        if self.lines.len() > MAX_LINES {
            let excess = self.lines.len() - MAX_LINES;
            self.lines.drain(..excess);
        }
    }

    fn finish(&mut self, failed: bool) {
        self.finished = true;
        self.failed = failed;
        self.tail.clear();
    }
}

#[derive(Clone, Debug)]
pub struct Row {
    pub kind: RowKind,
    pub content: String,
    /// The result text of a tool part, kept beside its call description.
    pub detail: Option<String>,
    pub tool: Option<String>,
    pub success: Option<bool>,
    pub step: Option<usize>,
    pub document: Option<DocumentRef>,
    /// The arguments the call ran with. The collapsed row says what the call
    /// is in words; the expanded body shows the command or arguments it ran.
    pub args: Option<serde_json::Value>,
    /// The full output the tool returned (clipped by the server). `detail` is
    /// the one-line summary; this is what the expanded body shows.
    pub result: Option<String>,
    pub error: Option<String>,
    /// What the call changed on disk: path, added/removed lines, diff. The
    /// edit row shows the counts beside the file and the diff in its body.
    pub change: Option<FileChange>,
    pub activity: Option<ActivityFeed>,
}

impl Row {
    fn new(kind: RowKind, content: impl Into<String>) -> Self {
        Self {
            kind,
            activity: None,
            content: content.into(),
            detail: None,
            tool: None,
            success: None,
            step: None,
            document: None,
            args: None,
            result: None,
            error: None,
            change: None,
        }
    }
}

/// One model call's thinking, kept with the turn it belongs to.
///
/// A thought is opened by `AgentCallStarted`, grows with each `Reasoning`
/// delta stamped with the same call id, and is closed by `AgentCallEnded`.
/// Because the call carries its plan step, the thought lives in the turn's
/// chronological stream at the point it happened - under the step it was
/// thinking for - rather than in one pile at the top of the turn.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Thought {
    /// The model call that produced this thought, when the server named one.
    pub call_id: Option<String>,
    /// Which call thought it: "planning", "drafting", "repairing",
    /// "replanning", "answering".
    pub phase: Option<String>,
    /// The plan step this thought was thinking for, when it was inside one.
    /// The planning call has none - it happens before there is a step.
    pub step: Option<usize>,
    pub text: String,
    pub tokens: usize,
    /// The ceiling this call was given, so a stored thought still shows the
    /// scale it was thought against rather than a bare count.
    pub budget: Option<usize>,
    pub effort: Option<String>,
    pub started_at: Option<f64>,
    pub ended_at: Option<f64>,
    /// Still streaming. The live disclosure ticks its clock while open and
    /// drops an empty thought when it closes.
    pub open: bool,
}

/// One assistant text part, streamed token by token into the timeline.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextPart {
    pub call_id: Option<String>,
    pub step: Option<usize>,
    pub text: String,
    pub open: bool,
}

/// A call whose text is not typed into the reply - a drafted file body or a
/// call's JSON - reporting what it has written so far.
///
/// This is the proof a long silent write is still going: tokens and characters
/// climb, the clock ticks, and the tail shows the latest lines. It lives only
/// while the call is open - `AgentCallEnded` clears it and the tool row that
/// follows is the result.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OutputProgress {
    pub call_id: Option<String>,
    /// What is being written, named the way the reader knows it: "index.html",
    /// "the call".
    pub target: String,
    pub tokens: usize,
    pub chars: usize,
    pub tail: String,
    /// When the first report for this call arrived, so the rate and the clock
    /// measure this write rather than the turn.
    pub started_at: f64,
}

/// One item in a turn's chronological stream: a thought, a tool part, an
/// activity row or assistant text.
#[derive(Clone, Debug)]
pub enum Entry {
    Thought(Thought),
    Row(Row),
    Text(TextPart),
}

#[derive(Clone, Debug)]
pub struct StreamEntry {
    pub id: u64,
    pub entry: Entry,
}

impl StreamEntry {
    pub fn step(&self) -> Option<usize> {
        match &self.entry {
            Entry::Thought(thought) => thought.step,
            Entry::Row(row) => row.step,
            Entry::Text(text) => text.step,
        }
    }
}

#[derive(Clone, Default, Debug)]
pub struct Live {
    pub active: bool,
    pub content: String,
    /// Everything that happened this turn, in arrival order: thoughts and
    /// rows interleaved exactly as they streamed. This is the one source the
    /// transcript draws from, so a thought can never be separated from the
    /// step it belongs to.
    pub stream: Vec<StreamEntry>,
    pub next_id: u64,
    /// The plan step the turn is in, as the server last said.
    pub step: Option<usize>,
    /// The plan's text while it is being written, for the drafting panel. Never
    /// the reply: a plan is JSON, and braces in the bubble are the wrong thing.
    pub plan_draft: String,
    /// The latest report from the call now open, when its output is not typed
    /// into the reply (a drafted file body or a call's JSON).
    pub output: Option<OutputProgress>,
    pub plan: Option<Plan>,
    pub plan_goal: Option<String>,
    pub announce: Option<String>,
    pub phase: Option<String>,
    pub mode: Option<String>,
    pub mode_source: Option<String>,
    /// When the turn started, so elapsed time survives a silent prefill.
    pub started_at: Option<f64>,
    /// The level of the call now open, for the fallback thought label.
    pub effort: Option<String>,
}

fn push_entry(live: &mut Live, entry: Entry) -> u64 {
    let id = live.next_id;
    live.next_id += 1;
    live.stream.push(StreamEntry { id, entry });
    id
}

fn open_thought_index(live: &Live) -> Option<usize> {
    live.stream
        .iter()
        .rposition(|entry| matches!(&entry.entry, Entry::Thought(thought) if thought.open))
}

fn thought_index(live: &Live, call_id: Option<&str>) -> Option<usize> {
    match call_id {
        Some(call_id) => live.stream.iter().rposition(|entry| {
            matches!(
                &entry.entry,
                Entry::Thought(thought)
                    if thought.call_id.as_deref() == Some(call_id)
            )
        }),
        None => open_thought_index(live),
    }
}

/// Open a thought for a model call. Any thought left open by a previous call
/// is closed first, so two calls can never share one disclosure.
fn open_thought(
    live: &mut Live,
    call_id: Option<String>,
    phase: Option<String>,
    step: Option<usize>,
    budget: Option<usize>,
    effort: Option<String>,
    now: f64,
) -> u64 {
    close_thought(live, None, now);
    push_entry(
        live,
        Entry::Thought(Thought {
            call_id,
            phase,
            step,
            text: String::new(),
            tokens: 0,
            budget,
            effort,
            started_at: Some(now),
            ended_at: None,
            open: true,
        }),
    )
}

/// Close the open thought - or the one matching `call_id`. A thought that
/// thought nothing is removed rather than left as a blank disclosure.
fn close_thought(live: &mut Live, call_id: Option<&str>, now: f64) {
    let index = match call_id {
        Some(call_id) => live.stream.iter().rposition(|entry| {
            matches!(
                &entry.entry,
                Entry::Thought(thought)
                    if thought.open && thought.call_id.as_deref() == Some(call_id)
            )
        }),
        None => open_thought_index(live),
    };
    let Some(index) = index else {
        return;
    };
    let empty = match &mut live.stream[index].entry {
        Entry::Thought(thought) => {
            thought.open = false;
            thought.ended_at = Some(now);
            thought.text.is_empty() && thought.tokens == 0
        }
        Entry::Row(_) | Entry::Text(_) => false,
    };
    if empty {
        live.stream.remove(index);
    }
}

fn close_all_thoughts(live: &mut Live, now: f64) {
    while open_thought_index(live).is_some() {
        close_thought(live, None, now);
    }
}

/// One reasoning delta, applied to the thought of the call that produced it.
///
/// The call id is authoritative when the server sent one. Without it (an old
/// server) the delta joins the open thought, or opens one with the current
/// phase and step.
fn push_reasoning(
    live: &mut Live,
    content: &str,
    call_id: Option<String>,
    step: Option<usize>,
    now: f64,
) {
    let index = thought_index(live, call_id.as_deref())
        .or_else(|| open_thought_index(live));
    if let Some(index) = index {
        if let Entry::Thought(thought) = &mut live.stream[index].entry {
            thought.text.push_str(content);
            thought.tokens += 1;
            if thought.call_id.is_none() {
                thought.call_id = call_id;
            }
            return;
        }
    }
    let phase = live.phase.clone();
    let effort = live.effort.clone();
    push_entry(
        live,
        Entry::Thought(Thought {
            call_id,
            phase,
            step: step.or(live.step),
            text: content.to_string(),
            tokens: 1,
            budget: None,
            effort,
            started_at: Some(now),
            ended_at: None,
            open: true,
        }),
    );
}

/// Mark any still-open activity feeds as finished (turn stopped or finished
/// without a tool result row, e.g. a cancel).
fn close_activities(live: &mut Live, failed: bool) {
    for entry in &mut live.stream {
        if let Entry::Row(row) = &mut entry.entry {
            if let Some(feed) = row.activity.as_mut() {
                if !feed.finished {
                    feed.finish(failed || feed.failed);
                }
            }
        }
    }
}

fn push_row(live: &mut Live, row: Row) {
    push_entry(live, Entry::Row(row));
}

/// Append answer tokens to the open text part of the call that produced them.
fn push_token(live: &mut Live, token: &str, call_id: Option<String>, step: Option<usize>) {
    let index = live.stream.iter().rposition(|entry| match &entry.entry {
        Entry::Text(text) if text.open => match (&call_id, &text.call_id) {
            (Some(want), Some(have)) => want == have,
            (Some(_), None) => true,
            (None, _) => true,
        },
        _ => false,
    });
    if let Some(index) = index {
        if let Entry::Text(text) = &mut live.stream[index].entry {
            text.text.push_str(token);
            if text.call_id.is_none() {
                text.call_id = call_id;
            }
            return;
        }
    }
    push_entry(
        live,
        Entry::Text(TextPart {
            call_id,
            step,
            text: token.to_string(),
            open: true,
        }),
    );
}

/// Close the text part of a call, or every open text part when no call is named.
fn close_text(live: &mut Live, call_id: Option<&str>) {
    for entry in &mut live.stream {
        if let Entry::Text(text) = &mut entry.entry {
            if text.open && (call_id.is_none() || text.call_id.as_deref() == call_id) {
                text.open = false;
            }
        }
    }
    live.stream.retain(|entry| match &entry.entry {
        Entry::Text(text) => text.open || !text.text.is_empty(),
        _ => true,
    });
}

/// Make sure the final answer is in the timeline even when the server sent it
/// only in `MessageComplete` (an old server or a non-streamed reply).
fn ensure_text(live: &mut Live, content: &str) {
    let content = strip_run_report(content);
    if content.is_empty() {
        return;
    }
    if let Some(index) = live.stream.iter().rposition(|entry| matches!(entry.entry, Entry::Text(_))) {
        if let Entry::Text(text) = &mut live.stream[index].entry {
            text.text = content;
            text.open = false;
        }
    } else {
        push_entry(
            live,
            Entry::Text(TextPart {
                call_id: None,
                step: None,
                text: content,
                open: false,
            }),
        );
    }
}

/// Start a tool part. Its result updates this row in place when it arrives.
fn push_tool_call(
    live: &mut Live,
    content: &str,
    tool: &str,
    args: Option<serde_json::Value>,
    step: Option<usize>,
) {
    let mut row = Row::new(RowKind::Tool, content);
    row.tool = Some(tool.to_string());
    row.step = step;
    row.args = args.filter(|args| !args.is_null());
    push_row(live, row);
}

fn push_tool_result(
    live: &mut Live,
    content: &str,
    tool: Option<String>,
    success: bool,
    result: Option<String>,
    error: Option<String>,
    document: Option<DocumentRef>,
    change: Option<FileChange>,
    step: Option<usize>,
) {
    let index = live.stream.iter().rposition(|entry| match &entry.entry {
        Entry::Row(row) if row.kind == RowKind::Tool && row.success.is_none() && row.step == step => {
            match (&row.tool, &tool) {
                (Some(have), Some(want)) => have == want,
                _ => true,
            }
        }
        _ => false,
    });
    if let Some(index) = index {
        if let Entry::Row(row) = &mut live.stream[index].entry {
            row.success = Some(success);
            row.detail = Some(content.to_string());
            row.result = result;
            row.error = error;
            if change.is_some() {
                row.change = change;
            }
            if row.tool.is_none() {
                row.tool = tool;
            }
            if document.is_some() {
                row.document = document;
            }
            return;
        }
    }
    let mut row = Row::new(RowKind::Tool, content);
    row.tool = tool;
    row.success = Some(success);
    row.result = result;
    row.error = error;
    row.change = change;
    row.document = document;
    row.step = step;
    push_row(live, row);
}

fn note_position(live: &Live, step: usize) -> Option<usize> {
    live.stream.iter().rposition(|entry| {
        matches!(&entry.entry, Entry::Row(row) if row.kind == RowKind::Note && row.step == Some(step))
    })
}

#[derive(Clone, Debug)]
pub struct Message {
    pub id: String,
    pub role: String,
    pub content: String,
    pub plan: Option<Plan>,
    pub plan_goal: Option<String>,
    /// The work of this turn in the order it happened, thoughts included.
    pub stream: Vec<StreamEntry>,
    pub cancelled: bool,
    /// The turn paused at a limit with work left; the run can be resumed.
    pub paused: bool,
    pub turn: usize,
}

#[derive(Clone, Debug)]
pub struct ApprovalCard {
    pub id: String,
    pub tool: String,
    pub args: serde_json::Value,
    pub preview: Option<jynuu_protocol::DiffPreview>,
    pub description: Option<String>,
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct FileEntry {
    pub name: String,
    pub path: String,
    pub directory: bool,
    pub size: u64,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
pub struct WorkspaceInfo {
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub name: String,
}

/// One row of `/api/models`: a file the load gate accepts, or a model the
/// catalogue offers that still has to be downloaded.
#[derive(Clone, Debug, Default, serde::Deserialize)]
pub struct ModelChoice {
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub selected: bool,
    /// Not on disk yet; choosing it downloads it instead of loading it.
    #[serde(default)]
    pub downloadable: bool,
    /// The catalogue id, sent back when this row asks for its own download.
    #[serde(default)]
    pub model: Option<String>,
    /// What the whole model weighs, shards included, while it is not on disk.
    #[serde(default)]
    pub bytes: Option<u64>,
}

/// What a click on a picker row does.
///
/// One fact, one owner: the label a row shows and the call its click makes are
/// the same decision, so both come from here. They used to be two `if` chains
/// in two places, and the row that said "Running" while nothing was running was
/// the row whose click did nothing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RowAction {
    /// This file is what the engine is running: there is nothing to do.
    Nothing,
    /// Not on disk: choosing it fetches it.
    Download,
    /// On disk and not running: choosing it loads it.
    Load,
}

impl ModelChoice {
    /// Whether choosing this row loads a file, fetches one, or does nothing.
    pub fn row_action(&self) -> RowAction {
        if self.downloadable {
            RowAction::Download
        } else if self.selected {
            RowAction::Nothing
        } else {
            RowAction::Load
        }
    }

    /// What the row says its click would do.
    pub fn action(&self) -> &'static str {
        match self.row_action() {
            RowAction::Nothing => "Running",
            RowAction::Download => "Download",
            RowAction::Load => "Load",
        }
    }

    /// The size a download row shows, in the units a person reads a disk in.
    pub fn size_label(&self) -> String {
        match self.bytes {
            Some(bytes) if bytes >= 1_000_000_000 => {
                format!("{:.1} GB", bytes as f64 / 1e9)
            }
            Some(bytes) if bytes > 0 => format!("{:.0} MB", bytes as f64 / 1e6),
            _ => String::new(),
        }
    }
}

/// A run this conversation left unfinished, as `/api/sessions/{id}/run`
/// reports it.
///
/// A turn that hits its ceiling ends `Stopped` rather than failed: the work
/// stands and the rest is still to do. The server has been able to continue
/// such a run for a while, but nothing in the window could ask it to - the flag
/// was reachable only by a client that set it by hand. This is what the
/// composer needs to offer that: what the run was for, and how far it got.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
pub struct RunOffer {
    #[serde(default)]
    pub resumable: bool,
    #[serde(default)]
    pub run_id: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub goal: String,
    /// The request the run was started for. It is what the transcript shows
    /// when the run is continued, because "continue" alone says nothing about
    /// what is being continued.
    #[serde(default)]
    pub message: String,
    #[serde(default)]
    pub done: usize,
    #[serde(default)]
    pub failed: usize,
    #[serde(default)]
    pub total: usize,
}

impl RunOffer {
    /// The one line the bar shows. Short, because it sits above the composer
    /// and the composer is what the reader is looking at.
    pub fn summary(&self) -> String {
        let goal = if self.goal.trim().is_empty() {
            self.message.trim().to_string()
        } else {
            self.goal.trim().to_string()
        };
        let goal = crate::api::clip(&goal, 90);
        let left = self.total.saturating_sub(self.done);
        let failed = if self.failed > 0 {
            format!(", {} failed", self.failed)
        } else {
            String::new()
        };
        format!("{} — {}/{} done{failed}, {left} to go", goal, self.done, self.total)
    }
}

/// A model's transfer, as `/api/model/download` and the socket report it.
/// `state` is "", "started", "progress", "done", "error" or "cancelled".
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
pub struct DownloadState {
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub downloading: bool,
    #[serde(default)]
    pub downloaded: u64,
    #[serde(default)]
    pub total: Option<u64>,
    #[serde(default)]
    pub message: Option<String>,
    /// Which model the bar belongs to. There is more than one now, and a
    /// nameless progress bar is a bar nobody can trust.
    #[serde(default)]
    pub model: Option<String>,
    /// The file being written, for a model published in shards.
    #[serde(default)]
    pub file: Option<String>,
}

/// Which heading a conversation sits under. Both arguments are epoch
/// milliseconds and `start_of_today` is the user's local midnight, so
/// "Yesterday" means their yesterday rather than UTC's.
pub fn bucket_for(timestamp_ms: f64, start_of_today_ms: f64) -> &'static str {
    const DAY: f64 = 86_400_000.0;
    if timestamp_ms >= start_of_today_ms {
        "Today"
    } else if timestamp_ms >= start_of_today_ms - DAY {
        "Yesterday"
    } else if timestamp_ms >= start_of_today_ms - 7.0 * DAY {
        "Previous 7 days"
    } else {
        "Older"
    }
}

/// Which section of the mode menu a preset opens. The presets belong to three
/// axes - what the agent produces, general work, and code - and a menu can say
/// so with a heading where a single row of segments could only guess with a
/// gap. A preset that continues the section before it returns an empty string.
pub fn preset_section(id: &str) -> &'static str {
    match id {
        "presentation" => "Documents",
        "general" => "General work",
        "code_review" => "Code",
        _ => "",
    }
}

/// What the thinking trigger says for a chosen level.
///
/// A level the server has not offered yet reads as "Thinking" rather than as a
/// blank chip, and a level it no longer offers falls back to the server's own
/// default instead of leaving the trigger naming something that cannot run.
pub fn thinking_label(levels: &[ThinkingLevel], chosen: &str) -> String {
    if levels.is_empty() {
        return "Thinking".to_string();
    }
    if let Some(level) = levels.iter().find(|level| level.id == chosen) {
        return level.name.clone();
    }
    levels
        .iter()
        .find(|level| level.default)
        .or_else(|| levels.last())
        .map(|level| level.name.clone())
        .unwrap_or_else(|| "Thinking".to_string())
}

/// The id to send for a chosen level: the choice when the server still offers
/// it, otherwise the server's default. `None` when nothing is known yet, so the
/// server decides rather than the UI guessing a name.
pub fn thinking_id(levels: &[ThinkingLevel], chosen: &str) -> Option<String> {
    if levels.is_empty() {
        return None;
    }
    if levels.iter().any(|level| level.id == chosen) {
        return Some(chosen.to_string());
    }
    levels
        .iter()
        .find(|level| level.default)
        .or_else(|| levels.last())
        .map(|level| level.id.clone())
}

/// Whether a conversation answers a search typed into the rail. An empty query
/// is not a filter: it matches everything, so the list needs no special case
/// for "the user has not typed yet".
pub fn session_matches(title: &str, query: &str) -> bool {    let needle = query.trim().to_lowercase();
    needle.is_empty() || title.to_lowercase().contains(&needle)
}

/// How long ago a conversation was last touched, in the coarsest unit that
/// still tells the reader something.
pub fn relative_time(timestamp_ms: f64, now_ms: f64) -> String {
    let seconds = ((now_ms - timestamp_ms) / 1000.0).max(0.0);
    if seconds < 60.0 {
        "just now".to_string()
    } else if seconds < 3_600.0 {
        format!("{}m ago", (seconds / 60.0) as u32)
    } else if seconds < 86_400.0 {
        format!("{}h ago", (seconds / 3_600.0) as u32)
    } else {
        format!("{}d ago", (seconds / 86_400.0) as u32)
    }
}

/// The last segment of a path, for the header chip. A drive root keeps its
/// colon ("C:") rather than disappearing behind a trailing separator.
pub fn workspace_label(path: &str) -> String {    let trimmed = path.trim_end_matches(['/', '\\']);
    trimmed
        .rsplit(['/', '\\'])
        .next()
        .filter(|segment| !segment.is_empty())
        .unwrap_or(path)
        .to_string()
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct FilesView {
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub entries: Vec<FileEntry>,
}

impl Default for FilesView {
    fn default() -> Self {
        Self { path: String::new(), entries: Vec::new() }
    }
}

pub fn empty_resources() -> ResourceReading {
    ResourceReading {
        cpu_percent: None,
        ram_used_gb: None,
        ram_total_gb: None,
        vram_used_gb: None,
        vram_total_gb: None,
        decode_tps: None,
    }
}

#[derive(Clone, Copy)]
pub struct Store {
    pub messages: RwSignal<Vec<Message>>,
    pub live: RwSignal<Live>,
    pub model: RwSignal<ModelStatus>,
    /// Whether the server has told this window which model is loaded. The
    /// socket says so on connect; a status read at boot is only a fallback for
    /// the moment before that, and must not overwrite what was announced.
    pub model_known: RwSignal<bool>,
    /// The files the model picker offers.
    pub models: RwSignal<Vec<ModelChoice>>,
    /// Where those files live: the default folder or the one chosen in the
    /// model menu (so weights can sit on another drive).
    pub models_folder: RwSignal<WorkspaceInfo>,
    pub download: RwSignal<DownloadState>,
    pub tools: RwSignal<Vec<ToolInfo>>,
    pub active_tools: RwSignal<Vec<String>>,
    pub forced_tools: RwSignal<Vec<String>>,
    pub presets: RwSignal<Vec<PresetInfo>>,
    pub preset: RwSignal<String>,
    /// The thinking levels the server offers, cheapest first.
    pub thinking_levels: RwSignal<Vec<ThinkingLevel>>,
    /// The level the next message will use. Empty until `/api/thinking`
    /// answers, so the server's default is what an unbooted window sends.
    pub thinking: RwSignal<String>,
    pub mode: RwSignal<Option<ModeInfo>>,
    pub sessions: RwSignal<Vec<SessionSummary>>,
    pub session_id: RwSignal<Option<String>>,
    /// The run this conversation left unfinished, when there is one.
    ///
    /// Refreshed when a conversation is opened and when a turn ends, which are
    /// the only two moments the answer can change. Cleared the moment a resume
    /// is sent, so the bar cannot be clicked twice for one run.
    pub resumable: RwSignal<Option<RunOffer>>,
    pub resources: RwSignal<ResourceReading>,
    pub approval: RwSignal<Option<ApprovalCard>>,
    /// The user has granted the agent unasked access to this workspace folder.
    ///
    /// Deliberately not persisted. It is a decision about a folder and a
    /// session, it is shown in red for as long as it is on, and a grant that
    /// survives a reload is a grant nobody remembers making. It resets when the
    /// workspace changes, because the folder is the whole scope of it.
    pub full_access: RwSignal<bool>,
    pub error: RwSignal<Option<String>>,
    pub connected: RwSignal<bool>,
    pub settings_open: RwSignal<bool>,
    /// Whether the feedback form is on screen.
    pub feedback_open: RwSignal<bool>,
    /// Which tab the Settings modal is on: "general", "tools" or "about".
    pub settings_tab: RwSignal<String>,
    /// Which tab the side panel is on: "files" or "live". This was
    /// `settings_tab`, which drove both tab strips - so opening Settings and
    /// choosing Tools left the side panel with neither tab lit, and the
    /// default "general" meant no side tab was lit on first paint either.
    pub panel_tab: RwSignal<String>,
    pub files: RwSignal<FilesView>,
    pub workspace: RwSignal<WorkspaceInfo>,
    /// Whether the folder chooser is on screen.
    pub workspace_picker: RwSignal<bool>,
    pub document: RwSignal<Option<DocumentRef>>,
    pub show_panel: RwSignal<bool>,
    /// Whether the conversation rail is on screen. The rail is where the
    /// history and Settings live, so hiding it has to leave a way back.
    pub show_sidebar: RwSignal<bool>,
    pub follow: RwSignal<bool>,
    pub booted: RwSignal<bool>,
    /// The durable tasks this install knows about, newest first.
    ///
    /// A task is not a message: it survives the turn that started it, the
    /// window that watched it and the process that ran it. So this list is
    /// seeded by a snapshot on connect and replaced wholesale by each update -
    /// a task's view is small and complete, and merging deltas would need the
    /// client to be right about what it missed while disconnected.
    pub tasks: RwSignal<Vec<TaskView>>,
    /// The latest context window usage the server measured.
    pub context_usage: RwSignal<Option<ContextUsage>>,
    /// The derived memory entries after any pin, unpin or forget action.
    pub memory: RwSignal<Vec<MemoryEntry>>,
    /// The last compaction summary: what survived and what it cost.
    pub last_compaction: RwSignal<Option<String>>,
    /// The last optional-note answer or skip explanation.
    pub context_note: RwSignal<Option<String>>,
}

/// The derived context view for one session, as `/api/sessions/{id}/context`
/// returns it. The transcript itself is loaded by `/messages` and is never
/// changed by these controls.
#[derive(Clone, Default, serde::Deserialize)]
pub struct SessionContext {
    #[serde(default)]
    #[allow(dead_code)]
    pub checkpoint_revision: u64,
    #[serde(default)]
    pub entries: Vec<MemoryEntry>,
    #[serde(default)]
    pub note: Option<OptionalContextNote>,
    #[serde(default)]
    pub usage: Option<ContextUsage>,
}

/// Whether the rail has room to be a column on first paint. Below 900px the
/// stylesheet turns it into an overlay, so it starts closed there.
fn rail_fits() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        if let Some(window) = web_sys::window() {
            if let Ok(width) = window.inner_width() {
                if let Some(width) = width.as_f64() {
                    return width > 900.0;
                }
            }
        }
    }
    true
}

impl Store {
    pub fn new() -> Self {
        Self {
            messages: RwSignal::new(Vec::new()),
            live: RwSignal::new(Live::default()),
            model: RwSignal::new(ModelStatus::default()),
            model_known: RwSignal::new(false),
            models: RwSignal::new(Vec::new()),
            models_folder: RwSignal::new(WorkspaceInfo::default()),
            download: RwSignal::new(DownloadState::default()),
            tools: RwSignal::new(Vec::new()),
            active_tools: RwSignal::new(Vec::new()),
            forced_tools: RwSignal::new(Vec::new()),
            presets: RwSignal::new(Vec::new()),
            preset: RwSignal::new("auto".to_string()),
            thinking_levels: RwSignal::new(Vec::new()),
            thinking: RwSignal::new(String::new()),
            mode: RwSignal::new(None),
            sessions: RwSignal::new(Vec::new()),
            session_id: RwSignal::new(None),
            resumable: RwSignal::new(None),
            resources: RwSignal::new(empty_resources()),
            approval: RwSignal::new(None),
            full_access: RwSignal::new(false),
            error: RwSignal::new(None),
            connected: RwSignal::new(false),
            settings_open: RwSignal::new(false),
            feedback_open: RwSignal::new(false),
            settings_tab: RwSignal::new("general".to_string()),
            panel_tab: RwSignal::new("files".to_string()),
            files: RwSignal::new(FilesView::default()),
            workspace: RwSignal::new(WorkspaceInfo::default()),
            workspace_picker: RwSignal::new(false),
            document: RwSignal::new(None),
            // The conversation is the point, so the panel starts shut and the
            // first paint is one column of chat beside the session rail.
            show_panel: RwSignal::new(false),
            // The rail is a column on a desktop window and an overlay on a
            // narrow one, where it starts closed so the first paint is the
            // conversation, not a drawer covering it.
            show_sidebar: RwSignal::new(rail_fits()),
            follow: RwSignal::new(true),
            booted: RwSignal::new(false),
            tasks: RwSignal::new(Vec::new()),
            context_usage: RwSignal::new(None),
            memory: RwSignal::new(Vec::new()),
            last_compaction: RwSignal::new(None),
            context_note: RwSignal::new(None),
        }
    }

    pub fn streaming(&self) -> bool {
        self.live.with(|live| live.active)
    }

    pub fn clear_conversation(&self) {
        self.messages.set(Vec::new());
        self.live.set(Live::default());
        self.session_id.set(None);
        // A new conversation has no history, so it has no unfinished run to
        // offer - and an offer left over from the last one would resume a run
        // this window is no longer looking at.
        self.resumable.set(None);
        self.memory.set(Vec::new());
        self.last_compaction.set(None);
        self.context_note.set(None);
        self.context_usage.set(None);
    }

    /// Apply one server event. This is the whole contract.
    pub fn apply(&self, event: ServerEvent) {
        match event {
            ServerEvent::TasksSnapshot { tasks } => {
                self.tasks.set(tasks);
            }
            ServerEvent::TaskUpdated { task } => {
                self.tasks.update(|tasks| match tasks.iter_mut().find(|held| held.id == task.id) {
                    Some(held) => *held = task,
                    None => tasks.push(task),
                });
                // Newest first, the same order the server sends: a task that
                // just moved is the one the reader is looking for.
                self.tasks.update(|tasks| tasks.sort_by_key(|task| std::cmp::Reverse(task.updated_at)));
            }
            ServerEvent::Token { token, call_id, step, .. } => {
                self.connected.set(true);
                self.live.update(|live| {
                    live.active = true;
                    live.announce = None;
                    live.content.push_str(&token);
                    push_token(live, &token, call_id, step);
                });
            }
            ServerEvent::Reasoning { content, call_id, step, .. } => {
                let now = now_ms();
                self.live.update(|live| {
                    live.active = true;
                    live.announce = None;
                    push_reasoning(live, &content, call_id, step, now);
                });
            }
            ServerEvent::AgentCallStarted {
                call_id,
                phase,
                step,
                thinking_budget,
                effort,
                ..
            } => {
                let now = now_ms();
                self.live.update(|live| {
                    live.active = true;
                    live.announce = None;
                    live.step = step;
                    live.phase = Some(phase.clone());
                    live.effort = effort.clone();
                    // Progress belongs to the call that reported it: a new call
                    // starts with no report until its first token arrives.
                    live.output = None;
                    close_text(live, None);
                    // A fresh plan or re-plan call re-drafts from nothing.
                    if phase == "planning" || phase == "replanning" {
                        live.plan_draft.clear();
                    }
                    // A call with no thinking allowed has nothing to show;
                    // if it thinks anyway a delta opens the thought then.
                    if thinking_budget != Some(0) {
                        open_thought(
                            live,
                            Some(call_id),
                            Some(phase),
                            step,
                            thinking_budget,
                            effort,
                            now,
                        );
                    }
                });
            }
            ServerEvent::AgentCallEnded { call_id } => {
                let now = now_ms();
                self.live.update(|live| {
                    close_thought(live, Some(&call_id), now);
                    close_text(live, Some(&call_id));
                    live.output = None;
                });
            }
            ServerEvent::AgentPlanDraft { content } => {
                self.live.update(|live| {
                    live.active = true;
                    live.announce = None;
                    live.plan_draft.push_str(&content);
                });
            }
            ServerEvent::AgentOutputProgress { call_id, target, tokens, chars, tail, .. } => {
                let now = now_ms();
                self.live.update(|live| {
                    live.active = true;
                    live.announce = None;
                    // The clock measures this write, not the turn: a second
                    // call's rate starts from its own first report.
                    let started_at = live
                        .output
                        .as_ref()
                        .filter(|output| output.call_id == call_id)
                        .map(|output| output.started_at)
                        .unwrap_or(now);
                    live.output = Some(OutputProgress {
                        call_id,
                        target,
                        tokens,
                        chars,
                        tail,
                        started_at,
                    });
                });
            }
            ServerEvent::ProgressAnnounce { content } => {
                // Live only. Never a row, never persisted.
                self.live.update(|live| live.announce = Some(content));
            }
            ServerEvent::ToolProgress {
                step,
                tool,
                stage,
                done,
                total,
                line,
                kind,
                tail,
                tokens,
            } => {
                self.live.update(|live| {
                    live.active = true;
                    live.announce = None;
                    let step = step.or(live.step);
                    let open_index = live.stream.iter().rposition(|entry| match &entry.entry {
                        Entry::Row(row) => {
                            row.kind == RowKind::Activity
                                && row.step == step
                                && row
                                    .activity
                                    .as_ref()
                                    .is_some_and(|feed| !feed.finished)
                        }
                        _ => false,
                    });
                    if let Some(index) = open_index {
                        if let Entry::Row(row) = &mut live.stream[index].entry {
                            if let Some(feed) = row.activity.as_mut() {
                                // Naming and background placement run in parallel:
                                // copy/folder lines append to the log only, while
                                // `step` events move the stage header and stream
                                // events update the live JSON tail.
                                let is_stage_event = kind.as_deref() == Some("step");
                                if is_stage_event {
                                    if feed.stage != stage {
                                        feed.stage = stage.clone();
                                        feed.tail.clear();
                                        feed.tokens = 0;
                                    }
                                    feed.done = done;
                                    feed.total = total;
                                    row.content = stage;
                                    if !line.trim().is_empty() {
                                        feed.push_line(
                                            kind.as_deref().unwrap_or("info"),
                                            &line,
                                        );
                                    }
                                } else if !line.trim().is_empty() {
                                    feed.push_line(
                                        kind.as_deref().unwrap_or("info"),
                                        &line,
                                    );
                                }
                                if let Some(text) = tail {
                                    feed.tail = text;
                                    if let Some(count) = tokens {
                                        feed.tokens = count;
                                    }
                                    if total > 0 && !is_stage_event {
                                        feed.done = done;
                                        feed.total = total;
                                    }
                                }
                            }
                        }
                    } else {
                        let mut row = Row::new(RowKind::Activity, &stage);
                        row.step = step;
                        row.tool = Some(tool.clone());
                        let mut feed = ActivityFeed {
                            tool,
                            stage,
                            done,
                            total,
                            tail: tail.unwrap_or_default(),
                            tokens: tokens.unwrap_or(0),
                            ..ActivityFeed::default()
                        };
                        if !line.trim().is_empty() {
                            feed.push_line(kind.as_deref().unwrap_or("info"), &line);
                        }
                        row.activity = Some(feed);
                        push_row(live, row);
                    }
                });
            }
            ServerEvent::ProgressNotice { content, step } => {
                // A run's raw outcome report is diagnostic; the transcript
                // keeps the model's answer, not the appended dump.
                if is_run_report(&content) {
                    return;
                }
                self.live.update(|live| {
                    live.active = true;
                    live.announce = None;
                    let mut row = Row::new(RowKind::Notice, content);
                    row.step = step.or(live.step);
                    push_row(live, row);
                });
            }
            ServerEvent::ProgressToolCall { content, name, args, step } => {
                self.live.update(|live| {
                    live.active = true;
                    live.announce = None;
                    let step = step.or(live.step);
                    push_tool_call(live, &content, &name, Some(args.clone()), step);
                });
            }
            ServerEvent::ProgressToolResult {
                content,
                tool,
                success,
                result,
                error,
                document,
                change,
                step,
            } => {
                let tool_name = tool.clone();
                self.live.update(|live| {
                    live.active = true;
                    live.announce = None;
                    for entry in &mut live.stream {
                        if let Entry::Row(row) = &mut entry.entry {
                            if row.kind == RowKind::Activity {
                                if let Some(feed) = row.activity.as_mut() {
                                    if !feed.finished
                                        && (tool_name.is_empty() || feed.tool == tool_name)
                                    {
                                        feed.finish(!success);
                                    }
                                }
                            }
                        }
                    }
                    let tool = if tool.is_empty() { None } else { Some(tool) };
                    let step = step.or(live.step);
                    push_tool_result(
                        live,
                        &content,
                        tool,
                        success,
                        result.clone(),
                        error.clone(),
                        document.clone(),
                        change.clone(),
                        step,
                    );
                    if let Some(document) = document {
                        // The passage rides the result it was found by, so the
                        // reader can open the file from the row that named it.
                        self.document.set(Some(document));
                    }
                });
            }
            ServerEvent::ProgressNoteDelta { step, content } => {
                self.live.update(|live| {
                    if let Some(index) = note_position(live, step) {
                        if let Entry::Row(row) = &mut live.stream[index].entry {
                            row.content.push_str(&content);
                        }
                    } else {
                        let mut row = Row::new(RowKind::Note, content);
                        row.step = Some(step);
                        push_row(live, row);
                    }
                });
            }
            ServerEvent::ProgressNote { step, content } => {
                self.live.update(|live| {
                    let position = note_position(live, step);
                    match (position, content.trim().is_empty()) {
                        (Some(index), true) => {
                            live.stream.remove(index);
                        }
                        (Some(index), false) => {
                            if let Entry::Row(row) = &mut live.stream[index].entry {
                                row.content = content;
                            }
                        }
                        (None, false) => {
                            let mut row = Row::new(RowKind::Note, content);
                            row.step = Some(step);
                            push_row(live, row);
                        }
                        (None, true) => {}
                    }
                });
            }
            ServerEvent::ProgressStepComplete { content, step } => {
                self.live.update(|live| {
                    let mut row = Row::new(RowKind::Change, content);
                    row.step = step;
                    push_row(live, row);
                });
            }
            ServerEvent::AgentStarted {
                preset,
                mode_source,
                ..
            } => {
                self.connected.set(true);
                self.live.update(|live| {
                    live.active = true;
                    live.mode = Some(preset);
                    live.mode_source = Some(mode_source);
                });
            }
            ServerEvent::AgentPhase {
                phase,
                plan_step,
                thinking_budget,
                effort,
                ..
            } => {
                let now = now_ms();
                self.live.update(|live| {
                    live.step = plan_step;
                    live.phase = phase.clone();
                    if let Some(effort) = effort {
                        live.effort = Some(effort);
                    }
                    // An old server announced a call only by putting a budget
                    // on the phase. Keep that working, without double-opening
                    // a call the new `AgentCallStarted` already opened.
                    if thinking_budget.is_some() && open_thought_index(live).is_none() {
                        open_thought(
                            live,
                            None,
                            phase,
                            plan_step,
                            thinking_budget,
                            live.effort.clone(),
                            now,
                        );
                    }
                });
            }
            ServerEvent::AgentPlanUpdate { phase, plan, goal } => {
                self.live.update(|live| {
                    live.active = true;
                    live.announce = None;
                    live.plan = Some(plan);
                    // The draft's job is done the moment the plan exists; the
                    // to-do tracker draws it from here.
                    live.plan_draft.clear();
                    if !goal.trim().is_empty() {
                        live.plan_goal = Some(goal);
                    }
                    if phase.is_some() {
                        live.phase = phase;
                    }
                });
            }
            ServerEvent::AgentStopped { .. } => {
                let now = now_ms();
                self.live.update(|live| {
                    live.phase = Some("stopped".to_string());
                    close_activities(live, true);
                    close_all_thoughts(live, now);
                    close_text(live, None);
                });
            }
            ServerEvent::AgentComplete { .. } => {
                self.live.update(|live| live.announce = None);
            }
            ServerEvent::MessageComplete {
                message_id,
                content,
                cancelled,
                paused,
                plan,
                plan_goal,
                ..
            } => {
                // The raw outcome report stays out of the transcript.
                let content = strip_run_report(&content);
                // Close any call still open (a cancelled turn or an old
                // server), so its thought is finished in the stored message.
                let mut live = self.live.get_untracked();
                close_activities(&mut live, cancelled);
                close_all_thoughts(&mut live, now_ms());
                close_text(&mut live, None);
                ensure_text(&mut live, &content);
                let stream = live.stream.clone();
                let turn = self.messages.with(|messages| {
                    messages.iter().filter(|message| message.role == "assistant").count() + 1
                });
                self.messages.update(|messages| {
                    messages.push(Message {
                        id: message_id,
                        role: "assistant".into(),
                        content,
                        plan,
                        plan_goal,
                        stream,
                        cancelled,
                        paused,
                        turn,
                    });
                });
                self.live.set(Live::default());
                // Deliberately not `follow.set(true)`. A reader who scrolled up
                // during the turn is reading something, and finishing a turn
                // they had stopped watching is not a reason to yank the view
                // away from them. Following resumes when they scroll back to
                // the bottom themselves.
            }
            ServerEvent::ToolApproval {
                id,
                tool,
                args,
                preview,
                description,
                ..
            } => {
                self.approval.set(Some(ApprovalCard {
                    id,
                    tool,
                    args,
                    preview,
                    description,
                }));
            }
            ServerEvent::ApprovalResponse { .. } => {
                self.approval.set(None);
            }
            ServerEvent::DocumentScreen {
                path,
                anchor,
                anchor_name,
                quote,
            } => {
                self.document.set(Some(DocumentRef {
                    path,
                    anchor,
                    anchor_name,
                    quote,
                }));
            }
            // The Files pane opened the file itself, so there is nothing to
            // draw; the event keeps a second client on the same subject.
            ServerEvent::DocumentFocused { .. } => {}
            // Which model the engine is running, announced when it changes and
            // once per connect. Without this the header kept whatever it read
            // at first paint, which is the moment startup auto-load is still
            // starting the engine: "No model loaded" about a model that was
            // loading the whole time.
            ServerEvent::ModelStatus { status } => {
                self.model_known.set(true);
                self.model.set(status);
            }
            ServerEvent::ModelDownload {
                state,
                downloaded,
                total,
                message,
                model,
                file,
            } => {
                if state == "error" {
                    if let Some(message) = message.clone() {
                        self.error.set(Some(message));
                    }
                }
                self.download.set(DownloadState {
                    downloading: matches!(state.as_str(), "started" | "progress"),
                    state,
                    downloaded,
                    total,
                    message,
                    model,
                    file,
                });
            }
            // Another window chose a folder. The picker itself reloads; this
            // keeps the header chip and the next turn on the same root.
            ServerEvent::WorkspaceChanged { path } => {
                let moved = self.workspace.with(|current| current.path != path);
                self.workspace.set(WorkspaceInfo {
                    name: workspace_label(&path),
                    path,
                });
                // The grant is per folder, so a folder another window chose is
                // not one this window granted access to.
                if moved {
                    self.full_access.set(false);
                }
            }
            ServerEvent::Error { message } => {
                if message.contains("Waiting for the backend") {
                    self.connected.set(false);
                } else if message.contains("Reconnecting") {
                    self.connected.set(false);
                    self.error.set(Some(message));
                } else {
                    self.error.set(Some(message));
                }
            }
            ServerEvent::Heartbeat { .. } => {
                self.connected.set(true);
                self.error.set(None);
            }
            ServerEvent::Pong { .. } => {
                self.connected.set(true);
            }
            ServerEvent::Done {} => {}
            ServerEvent::ToolCall { .. } | ServerEvent::ToolResult { .. } => {}
            ServerEvent::ContextUsage { usage } => {
                self.context_usage.set(Some(usage));
            }
            ServerEvent::ContextCompacted { message, usage, .. } => {
                self.context_usage.set(Some(usage));
                self.last_compaction.set(Some(message));
            }
            ServerEvent::MemoryUpdated { entries, message, .. } => {
                self.memory.set(entries);
                self.last_compaction.set(Some(message));
            }
            ServerEvent::ContextNote { note, message, .. } => {
                let text = match note {
                    Some(note) if !note.sources.is_empty() => {
                        format!("{} (sources: {})", note.text, note.sources.join(", "))
                    }
                    Some(note) => note.text,
                    None => message,
                };
                self.context_note.set(Some(text));
            }
            // A background command started, finished, failed or was cancelled.
            // Nothing is drawn for it here: the session is resumed with the
            // result when it settles, and that turn's own events - its message,
            // its steps, its answer - are what the timeline shows. A pane that
            // lists what is still running is still to be written.
            ServerEvent::BackgroundCommand { .. } => {}
        }
    }

    /// Restore a stored conversation. The plan rides the reply, so a reloaded
    /// turn draws the same steps it drew live.
    pub fn hydrate(&self, messages: Vec<jynuu_protocol::StoredMessage>) {
        let mut turn = 0;
        let list: Vec<Message> = messages
            .into_iter()
            .map(|message| {
                if message.role == "assistant" {
                    turn += 1;
                }
                let mut next_id = 0u64;
                let mut stream: Vec<StreamEntry> = Vec::new();
                for row in serde_json::from_value::<Vec<jynuu_protocol::ActivityRow>>(
                    message.steps.clone(),
                )
                .unwrap_or_default()
                {
                    // A stored edit carries its counts in a following `change`
                    // row (`path (+N -M)`): fold them into the edit's own row
                    // instead of drawing a second line for the same file.
                    if row.kind == "change" {
                        if let Some((path, added, removed)) = parse_change_row(&row.content) {
                            let index = stream.iter().rposition(|entry| {
                                matches!(&entry.entry, Entry::Row(existing)
                                    if existing.kind == RowKind::Tool
                                        && existing.success.is_some()
                                        && existing.step == row.step_number)
                            });
                            if let Some(index) = index {
                                if let Entry::Row(existing) = &mut stream[index].entry {
                                    existing.change = Some(FileChange {
                                        path,
                                        added,
                                        removed,
                                        diff: String::new(),
                                    });
                                }
                                continue;
                            }
                        }
                    }
                    if row.kind == "tool_result" {
                        let tool = row.tool_name.clone();
                        let index = stream.iter().rposition(|entry| match &entry.entry {
                            Entry::Row(existing)
                                if existing.kind == RowKind::Tool
                                    && existing.success.is_none()
                                    && existing.step == row.step_number =>
                            {
                                match (&existing.tool, &tool) {
                                    (Some(have), Some(want)) => have == want,
                                    _ => true,
                                }
                            }
                            _ => false,
                        });
                        if let Some(index) = index {
                            if let Entry::Row(existing) = &mut stream[index].entry {
                                existing.success = row.success.or(Some(true));
                                existing.detail = Some(row.content);
                                if existing.tool.is_none() {
                                    existing.tool = tool;
                                }
                                if row.document.is_some() {
                                    existing.document = row.document;
                                }
                            }
                            continue;
                        }
                    }
                    let entry = if row.kind == "thinking" {
                        Entry::Thought(Thought {
                            call_id: None,
                            phase: None,
                            step: row.step_number,
                            text: row.content,
                            tokens: 0,
                            budget: None,
                            effort: None,
                            started_at: None,
                            ended_at: None,
                            open: false,
                        })
                    } else {
                        let kind = match row.kind.as_str() {
                            "tool_call" | "tool_result" => RowKind::Tool,
                            "note" => RowKind::Note,
                            "notice" => RowKind::Notice,
                            "change" | "step" => RowKind::Change,
                            _ => continue,
                        };
                        // A stored outcome report is not part of the work.
                        if kind == RowKind::Notice && is_run_report(&row.content) {
                            continue;
                        }
                        let success = if row.kind == "tool_result" {
                            row.success.or(Some(true))
                        } else {
                            row.success
                        };
                        let change = if kind == RowKind::Change {
                            parse_change_row(&row.content).map(|(path, added, removed)| FileChange {
                                path,
                                added,
                                removed,
                                diff: String::new(),
                            })
                        } else {
                            None
                        };
                        Entry::Row(Row {
                            kind,
                            content: row.content,
                            detail: None,
                            tool: row.tool_name,
                            success,
                            step: row.step_number,
                            document: row.document,
                            args: None,
                            result: None,
                            error: None,
                            change,
                            activity: None,
                        })
                    };
                    stream.push(StreamEntry { id: next_id, entry });
                    next_id += 1;
                }
                let content = if message.role == "assistant" {
                    strip_run_report(&message.content)
                } else {
                    message.content
                };
                if message.role == "assistant" && !content.is_empty() {
                    stream.push(StreamEntry {
                        id: next_id,
                        entry: Entry::Text(TextPart {
                            text: content.clone(),
                            ..Default::default()
                        }),
                    });
                }
                Message {
                    id: message.id,
                    role: message.role,
                    content,
                    plan: message.plan,
                    plan_goal: message.plan_goal,
                    stream,
                    cancelled: false,
                    paused: message.paused,
                    turn,
                }
            })
            .collect();
        self.messages.set(list);
        self.live.set(Live::default());
    }
}

impl Default for Store {
    fn default() -> Self {
        Self::new()
    }
}

/// Notes are lifted out of arrival order and placed after the actions of the
/// step they name. The wire delivers a note before its step's own result row,
/// so trusting arrival order draws the sentence above the action it describes.
pub fn ordered_rows(rows: &[Row]) -> Vec<Row> {
    let mut ordered: Vec<Row> = Vec::with_capacity(rows.len());
    let mut notes: Vec<Row> = Vec::new();
    for row in rows {
        if row.kind == RowKind::Note {
            notes.push(row.clone());
        } else {
            ordered.push(row.clone());
        }
    }
    for note in notes {
        let step = note.step;
        let insert_at = ordered
            .iter()
            .rposition(|row| row.step.is_some() && row.step == step)
            .map(|index| index + 1)
            .unwrap_or(ordered.len());
        ordered.insert(insert_at, note);
    }
    ordered
}

/// The plan's outcome, computed once so the live card and the stored one cannot
/// disagree about whether a turn went wrong.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PlanOutcome {
    pub done: usize,
    pub failed: usize,
    pub never_ran: usize,
    pub interrupted: usize,
    pub replaced: usize,
    pub total: usize,
}

impl PlanOutcome {
    pub fn of(plan: &Plan) -> Self {
        use jynuu_protocol::StepStatus;
        // A branch is a task, not a step: counting it would say "14 steps" for
        // four tasks and ten calls, and the pending mark on a task node would
        // read as work that never ran.
        let mut outcome = PlanOutcome::default();
        for step in plan.steps.iter().filter(|step| !step.is_branch()) {
            outcome.total += 1;
            match step.status {
                StepStatus::Done => outcome.done += 1,
                StepStatus::Failed => outcome.failed += 1,
                StepStatus::Pending => outcome.never_ran += 1,
                StepStatus::Running => outcome.interrupted += 1,
                StepStatus::Skipped => outcome.never_ran += 1,
                StepStatus::Superseded => outcome.replaced += 1,
            }
        }
        outcome
    }

    pub fn is_clean(&self) -> bool {
        self.failed == 0 && self.interrupted == 0 && self.never_ran == 0
    }

    pub fn verdict(&self) -> &'static str {
        if self.failed > 0 {
            "failed"
        } else if self.interrupted > 0 {
            "interrupted"
        } else if self.never_ran > 0 {
            "incomplete"
        } else {
            "done"
        }
    }
}

/// The plan the to-do dock follows: the live turn's plan while it runs,
/// otherwise the newest plan in the open conversation.
pub fn active_plan(store: &Store) -> Option<Plan> {
    let live = store.live.with(|live| {
        if live.active {
            live.plan.clone()
        } else {
            None
        }
    });
    if live.is_some() {
        return live;
    }
    store.messages.with(|messages| {
        messages
            .iter()
            .rev()
            .find(|message| message.role == "assistant" && message.plan.is_some())
            .and_then(|message| message.plan.clone())
    })
}

/// One row of the to-do list: a plan step, indented under its task.
#[derive(Clone, Debug)]
pub struct TodoRow {
    pub step: jynuu_protocol::PlanStep,
    pub depth: usize,
    /// A task heading that owns children rather than a call of its own.
    pub group: bool,
    /// Counted in the `done/total` progress. A group with children is not;
    /// its children are. A branch with no children yet is counted itself.
    pub counted: bool,
}

/// Flatten a plan into the checklist the to-do dock draws, in plan order.
///
/// The answer step is not a to-do: it is how the turn reports the work, not
/// one of the tasks. Superseded steps are retired by a re-plan and dropped.
/// A direct turn with no tool steps falls back to its only step so the dock
/// still has something to show while it answers.
pub fn todo_rows(plan: &Plan) -> Vec<TodoRow> {
    use jynuu_protocol::StepStatus;
    let candidates: Vec<&jynuu_protocol::PlanStep> = plan
        .steps
        .iter()
        .filter(|step| !step.is_answer() && step.status != StepStatus::Superseded)
        .collect();
    let has_work = candidates.iter().any(|step| !step.is_branch());
    let base: Vec<&jynuu_protocol::PlanStep> = if has_work {
        candidates
    } else {
        plan.steps.iter().filter(|step| !step.is_branch()).collect()
    };
    let in_base = |number: usize| base.iter().any(|step| step.number == number);

    fn walk(
        step: &jynuu_protocol::PlanStep,
        depth: usize,
        base: &[&jynuu_protocol::PlanStep],
        rows: &mut Vec<TodoRow>,
        visited: &mut std::collections::BTreeSet<usize>,
    ) {
        if !visited.insert(step.number) {
            return;
        }
        let children: Vec<&jynuu_protocol::PlanStep> = base
            .iter()
            .copied()
            .filter(|child| child.parent == Some(step.number))
            .collect();
        let group = step.is_branch() || !children.is_empty();
        let counted = !group || children.is_empty();
        rows.push(TodoRow { step: step.clone(), depth, group, counted });
        for child in children {
            walk(child, depth + 1, base, rows, visited);
        }
    }

    let mut rows = Vec::new();
    let mut visited = std::collections::BTreeSet::new();
    for step in base.iter().copied() {
        if step.parent.map(|parent| !in_base(parent)).unwrap_or(true) {
            walk(step, 0, &base, &mut rows, &mut visited);
        }
    }
    rows
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct TodoProgress {
    pub done: usize,
    pub total: usize,
    pub failed: usize,
}

/// How many to-dos are done, against how many there are. The dock button
/// shows this as `1/4`, `2/4`, ...; a failed step is not done.
pub fn todo_progress(plan: &Plan) -> TodoProgress {
    use jynuu_protocol::StepStatus;
    let mut progress = TodoProgress::default();
    for row in todo_rows(plan) {
        if !row.counted {
            continue;
        }
        progress.total += 1;
        match row.step.status {
            StepStatus::Done => progress.done += 1,
            StepStatus::Failed => progress.failed += 1,
            _ => {}
        }
    }
    progress
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_protocol::{PlanStep, StepStatus};

    #[test]
    fn an_appended_run_report_is_stripped_from_a_stored_answer() {
        let answer = "The invoice is in invoice.html.\n\nDone: 6/6 (verified 1, unverified 5)\nTasks:\n- build: done\nRequirements: 1 of 1 satisfied\nVerification:\n- L1 Execution: 1 passed\nFinal status: COMPLETE";
        assert_eq!(strip_run_report(answer), "The invoice is in invoice.html.");
        assert!(is_run_report("Done: 6/6 (verified 1, unverified 5)\nTasks:\n- build"));
        assert!(!is_run_report("The invoice is in invoice.html."));
    }

    #[test]
    fn prose_that_merely_mentions_done_counts_is_kept() {
        let answer = "All tests pass.\nDone: 6/6 (verified 1, unverified 5) means six steps ran.";
        assert_eq!(strip_run_report(answer), answer);
        assert_eq!(strip_run_report("Just an answer."), "Just an answer.");
        assert_eq!(strip_run_report("Done: 2/2 (verified 2, unverified 0)"), "");
    }

    #[test]
    fn a_stored_report_notice_is_not_drawn_in_the_timeline() {
        let store = Store::new();
        store.apply(ServerEvent::ProgressNotice {
            content: "Done: 6/6 (verified 1, unverified 5)\nFinal status: COMPLETE".into(),
            step: Some(1),
        });
        assert!(
            store.live.with(|live| live.stream.is_empty()),
            "the outcome report is not a row"
        );
    }

    #[test]
    fn tool_progress_streams_into_one_activity_card_and_finishes_on_result() {
        let store = Store::new();
        let progress = |stage: &str, done: usize, line: &str, kind: &str| {
            ServerEvent::ToolProgress {
                step: Some(1),
                tool: "organize_files".into(),
                stage: stage.into(),
                done,
                total: 500,
                line: line.into(),
                kind: Some(kind.into()),
                tail: Some("{\"results\":".into()),
                tokens: Some(done),
            }
        };
        store.apply(progress("Naming batch 1 of 14", 0, "Batch 1 started", "step"));
        store.apply(progress("Naming batch 1 of 14", 40, "old.html  ->  New Name.html", "rename"));
        store.apply(progress("Naming batch 2 of 14", 40, "Batch 2 started", "step"));

        store.live.with(|live| {
            let cards: Vec<&ActivityFeed> = live
                .stream
                .iter()
                .filter_map(|entry| match &entry.entry {
                    Entry::Row(row) if row.kind == RowKind::Activity => row.activity.as_ref(),
                    _ => None,
                })
                .collect();
            assert_eq!(cards.len(), 1, "one running tool keeps one activity card");
            let feed = cards[0];
            assert_eq!(feed.stage, "Naming batch 2 of 14");
            assert_eq!(feed.lines.len(), 3);
            assert_eq!(feed.done, 40);
        });

        store.apply(ServerEvent::ProgressToolResult {
            content: "Organized 500 file(s)".into(),
            tool: "organize_files".into(),
            success: true,
            result: Some("Organized 500".into()),
            error: None,
            document: None,
            change: None,
            step: Some(1),
        });
        store.live.with(|live| {
            assert!(live.stream.iter().any(|entry| matches!(
                &entry.entry,
                Entry::Row(row) if row.kind == RowKind::Activity
                    && row.activity.as_ref().is_some_and(|f| f.finished && f.tail.is_empty())
            )));
        });
    }

    #[test]
    fn concurrent_copy_lines_do_not_bounce_naming_stage_or_clear_its_json_tail() {
        let store = Store::new();
        store.apply(ServerEvent::ToolProgress {
            step: Some(1),
            tool: "organize_files".into(),
            stage: "Naming batch 1 of 13".into(),
            done: 0,
            total: 500,
            line: "Batch 1 started".into(),
            kind: Some("step".into()),
            tail: None,
            tokens: None,
        });
        store.apply(ServerEvent::ToolProgress {
            step: Some(1),
            tool: "organize_files".into(),
            stage: "Naming batch 1 of 13".into(),
            done: 12,
            total: 500,
            line: String::new(),
            kind: None,
            tail: Some("{\"results\":[{\"id\":1".into()),
            tokens: Some(80),
        });
        store.apply(ServerEvent::ToolProgress {
            step: Some(1),
            tool: "organize_files".into(),
            stage: "Placing & verifying copies".into(),
            done: 1,
            total: 500,
            line: "New folder: organized/Documents/".into(),
            kind: Some("info".into()),
            tail: None,
            tokens: None,
        });
        store.apply(ServerEvent::ToolProgress {
            step: Some(1),
            tool: "organize_files".into(),
            stage: "Placing & verifying copies".into(),
            done: 1,
            total: 500,
            line: "a.txt  ->  organized/Documents/A.txt".into(),
            kind: Some("copy".into()),
            tail: None,
            tokens: None,
        });
        store.live.with(|live| {
            let feed = live
                .stream
                .iter()
                .find_map(|entry| match &entry.entry {
                    Entry::Row(row) => row.activity.as_ref(),
                    _ => None,
                })
                .expect("activity card");
            assert_eq!(feed.stage, "Naming batch 1 of 13", "copy log does not move stage header");
            assert_eq!(feed.done, 12, "copy log does not overwrite naming counter");
            assert_eq!(feed.tail, "{\"results\":[{\"id\":1", "copy log keeps live naming tail");
            assert_eq!(feed.tokens, 80);
            assert_eq!(feed.lines.len(), 3);
        });
    }

    #[test]
    fn a_change_row_parses_its_path_and_counts() {
        assert_eq!(
            parse_change_row(r"C:/work/src/store.rs (+49 -0)"),
            Some((r"C:/work/src/store.rs".to_string(), 49, 0))
        );
        assert_eq!(parse_change_row("no counts here"), None);
    }

    #[test]
    fn a_live_edit_result_carries_its_change_counts_and_diff() {
        let store = Store::new();
        store.live.set(Live { active: true, ..Live::default() });
        store.apply(ServerEvent::ProgressToolCall {
            content: "Edit C://work//a.rs".into(),
            name: "edit".into(),
            args: serde_json::json!({ "path": "C://work//a.rs" }),
            step: Some(1),
        });
        store.apply(ServerEvent::ProgressToolResult {
            content: "Edited C://work//a.rs (1 replacement(s))".into(),
            tool: "edit".into(),
            success: true,
            result: Some("full file".into()),
            error: None,
            document: None,
            change: Some(FileChange {
                path: "C://work//a.rs".into(),
                added: 4,
                removed: 1,
                diff: "@@ -1 +1 @@\n-old\n+new".into(),
            }),
            step: Some(1),
        });
        store.live.with(|live| {
            let Entry::Row(row) = &live.stream[0].entry else {
                panic!("the edit row must exist");
            };
            let change = row.change.as_ref().expect("the edit keeps its change");
            assert_eq!((change.added, change.removed), (4, 1));
            assert!(change.diff.contains("+new"));
        });
    }

    #[test]
    fn a_stored_change_row_folds_into_the_edit_row() {
        let store = Store::new();
        let rows = serde_json::json!([
            {"kind": "tool_call", "content": "Edit a.rs", "tool_name": "edit", "step_number": 1},
            {"kind": "tool_result", "content": "Edited a.rs (1 replacement(s))", "tool_name": "edit", "success": true, "step_number": 1},
            {"kind": "change", "content": "a.rs (+49 -0)", "tool_name": "edit", "success": true, "step_number": 1}
        ]);
        store.hydrate(vec![jynuu_protocol::StoredMessage {
            id: "msg_edit".into(),
            session_id: "s".into(),
            role: "assistant".into(),
            content: "done".into(),
            plan: None,
            plan_goal: None,
            paused: false,
            steps: rows,
            created_at: String::new(),
        }]);
        store.messages.with(|messages| {
            let rows: Vec<&Row> = messages[0]
                .stream
                .iter()
                .filter_map(|entry| match &entry.entry {
                    Entry::Row(row) => Some(row),
                    _ => None,
                })
                .collect();
            assert_eq!(rows.len(), 1, "one edit, one row");
            let change = rows[0].change.as_ref().expect("the counts ride the edit row");
            assert_eq!((change.path.as_str(), change.added, change.removed), ("a.rs", 49, 0));
        });
    }

    fn row(kind: RowKind, content: &str, step: Option<usize>) -> Row {
        Row {
            kind,
            content: content.to_string(),
            detail: None,
            tool: None,
            success: None,
            step,
            document: None,
            args: None,
            result: None,
            error: None,
            change: None,
            activity: None,
        }
    }

    fn step(number: usize, status: StepStatus) -> PlanStep {
        PlanStep {
            number,
            description: format!("step {number}"),
            tool: Some("read".to_string()),
            parameters: serde_json::json!({}),
            status,
            result: None,
            error: None,
            added_in_replan: None,
            replan_reason: None,
            superseded_in_replan: false,
            ..PlanStep::default()
        }
    }

    fn plan(statuses: &[StepStatus]) -> Plan {
        Plan {
            goal: "do the thing".to_string(),
            steps: statuses
                .iter()
                .enumerate()
                .map(|(index, status)| step(index + 1, *status))
                .collect(),
            ..Plan::default()
        }
    }

    // --- rail search and the mode menu --------------------------------------

    /// A search is case-insensitive and ignores the space a hurried typist
    /// leaves at the end, so "  PRICING " finds the pricing conversation.
    #[test]
    fn a_search_ignores_case_and_surrounding_space() {
        assert!(session_matches("Find the file about pricing", "  PRICING "));
        assert!(session_matches("Find the file about pricing", "about"));
        assert!(!session_matches("Find the file about pricing", "invoices"));
    }

    /// An empty query is not a filter. Without this the rail would show
    /// "no conversations" the moment it opened.
    #[test]
    fn an_empty_search_matches_everything() {
        assert!(session_matches("anything", ""));
        assert!(session_matches("anything", "   "));
    }

    /// A query that matches nothing matches nothing, so the rail can say so
    /// rather than pretending the list is empty.
    #[test]
    fn a_search_that_matches_nothing_matches_nothing() {
        assert!(!session_matches("Reply with exactly: turn-one-ok", "walnut"));
    }

    /// The menu's headings are the three axes the presets belong to. A preset
    /// that continues a section returns nothing, so no heading is drawn twice.
    #[test]
    fn the_mode_menu_opens_a_section_at_each_axis() {
        assert_eq!(preset_section("presentation"), "Documents");
        assert_eq!(preset_section("general"), "General work");
        assert_eq!(preset_section("code_review"), "Code");
        assert_eq!(preset_section("document"), "");
        assert_eq!(preset_section("spreadsheet"), "");
        assert_eq!(preset_section("research"), "");
        assert_eq!(preset_section("debug"), "");
        assert_eq!(preset_section("a_preset_added_later"), "");
    }

    // --- the streaming discipline -------------------------------------------

    use jynuu_protocol::ServerEvent;

    fn started(call_id: &str, phase: &str, step: Option<usize>, budget: usize) -> ServerEvent {
        ServerEvent::AgentCallStarted {
            call_id: call_id.into(),
            phase: phase.into(),
            step,
            status: Some("running".into()),
            thinking_budget: Some(budget),
            effort: Some("medium".into()),
        }
    }

    fn reasoning(call_id: &str, step: Option<usize>, content: &str) -> ServerEvent {
        ServerEvent::Reasoning {
            content: content.into(),
            message_id: None,
            call_id: Some(call_id.into()),
            step,
        }
    }

    fn ended(call_id: &str) -> ServerEvent {
        ServerEvent::AgentCallEnded { call_id: call_id.into() }
    }

    fn tool_call(step: usize, content: &str) -> ServerEvent {
        ServerEvent::ProgressToolCall {
            content: content.into(),
            name: "read".into(),
            args: serde_json::json!({}),
            step: Some(step),
        }
    }

    fn tool_result(step: usize, content: &str) -> ServerEvent {
        ServerEvent::ProgressToolResult {
            content: content.into(),
            tool: "read".into(),
            success: true,
            result: None,
            error: None,
            document: None,
            change: None,
            step: Some(step),
        }
    }

    fn thoughts(live: &Live) -> Vec<&Thought> {
        live.stream
            .iter()
            .filter_map(|entry| match &entry.entry {
                Entry::Thought(thought) => Some(thought),
                _ => None,
            })
            .collect()
    }

    /// A call opens a thought, its reasoning deltas grow that thought, and the
    /// end marker closes it. The thought is stamped with the call's plan step,
    /// which is what lets the transcript place it under that step.
    #[test]
    fn a_call_opens_closes_and_stamps_its_own_thought() {
        let mut live = Live::default();
        let id = open_thought(
            &mut live,
            Some("call_1".into()),
            Some("planning".into()),
            Some(2),
            Some(768),
            Some("medium".into()),
            1_000.0,
        );
        push_reasoning(&mut live, "weighing", Some("call_1".into()), Some(2), 1_500.0);
        push_reasoning(&mut live, " options", Some("call_1".into()), Some(2), 1_600.0);
        close_thought(&mut live, Some("call_1"), 2_000.0);

        let kept = thoughts(&live);
        assert_eq!(kept.len(), 1);
        assert_eq!(live.stream[0].id, id);
        assert_eq!(kept[0].text, "weighing options");
        assert_eq!(kept[0].tokens, 2);
        assert_eq!(kept[0].step, Some(2), "the thought is filed under the step it served");
        assert_eq!(kept[0].phase.as_deref(), Some("planning"));
        assert_eq!(kept[0].budget, Some(768));
        assert_eq!(kept[0].started_at, Some(1_000.0));
        assert_eq!(kept[0].ended_at, Some(2_000.0));
        assert!(!kept[0].open);
    }

    /// A call that thought nothing leaves no blank disclosure behind.
    #[test]
    fn a_call_that_thought_nothing_leaves_no_thought_behind() {
        let mut live = Live::default();
        open_thought(&mut live, Some("call_1".into()), Some("planning".into()), None, Some(768), None, 1_000.0);
        close_thought(&mut live, Some("call_1"), 2_000.0);
        assert!(thoughts(&live).is_empty());
        assert!(live.stream.is_empty());
    }

    /// The reported bug, stated as a rule: step 1's thinking and step 2's
    /// thinking are two entries under their own steps, in arrival order - not
    /// one pile at the top of the turn.
    #[test]
    fn thinking_is_interleaved_with_the_step_it_belongs_to() {
        let store = Store::new();
        store.live.set(Live { active: true, ..Live::default() });
        store.apply(started("call_1", "planning", None, 768));
        store.apply(reasoning("call_1", None, "choosing steps"));
        store.apply(ended("call_1"));
        store.apply(started("call_2", "drafting", Some(1), 1024));
        store.apply(reasoning("call_2", Some(1), "drafting step one"));
        store.apply(ended("call_2"));
        store.apply(tool_call(1, "read a"));
        store.apply(tool_result(1, "a ok"));
        store.apply(started("call_3", "drafting", Some(2), 1024));
        store.apply(reasoning("call_3", Some(2), "drafting step two"));
        store.apply(ended("call_3"));
        store.apply(tool_call(2, "read b"));
        store.apply(tool_result(2, "b ok"));

        store.live.with(|live| {
            let order: Vec<(String, Option<usize>)> = live
                .stream
                .iter()
                .map(|entry| match &entry.entry {
                    Entry::Thought(thought) => (format!("think:{}", thought.text), thought.step),
                    Entry::Row(row) => (format!("row:{}", row.content), row.step),
                    Entry::Text(text) => (format!("text:{}", text.text), text.step),
                })
                .collect();
            assert_eq!(
                order,
                vec![
                    ("think:choosing steps".to_string(), None),
                    ("think:drafting step one".to_string(), Some(1)),
                    ("row:read a".to_string(), Some(1)),
                    ("think:drafting step two".to_string(), Some(2)),
                    ("row:read b".to_string(), Some(2)),
                ],
                "each thought sits beside the work of its own step, and a result updates its call row"
            );
        });
    }

    /// A row that arrives without a step of its own is stamped from the open
    /// call, so it cannot drift to whatever step ran last.
    #[test]
    fn a_row_without_a_step_falls_back_to_the_open_call() {
        let store = Store::new();
        store.apply(started("call_1", "drafting", Some(3), 512));
        store.apply(ServerEvent::ProgressNotice { content: "note".into(), step: None });
        store.live.with(|live| {
            let step = live.stream.iter().find_map(|entry| match &entry.entry {
                Entry::Row(row) => Some(row.step),
                _ => None,
            });
            assert_eq!(step, Some(Some(3)));
        });
    }

    fn output_progress(call_id: &str, target: &str, tokens: usize, tail: &str) -> ServerEvent {
        ServerEvent::AgentOutputProgress {
            call_id: Some(call_id.into()),
            step: Some(2),
            target: target.into(),
            tokens,
            chars: tokens * 4,
            tail: tail.into(),
        }
    }

    /// The reported bug, stated as a rule: while a drafted file body streams,
    /// the window gets a report with the target, the counts and the latest
    /// text, so the panel moves instead of freezing for the minutes the write
    /// takes. The tool row that follows the call is the result, so the report
    /// is cleared when the call ends.
    #[test]
    fn a_silent_write_reports_progress_until_its_call_ends() {
        let store = Store::new();
        store.apply(started("call_1", "drafting", Some(2), 2048));
        store.apply(output_progress("call_1", "index.html", 120, "const scene"));
        store.apply(output_progress("call_1", "index.html", 3_892, "renderer.render(scene, camera);"));
        store.live.with(|live| {
            let output = live.output.as_ref().expect("the report is kept while the call is open");
            assert_eq!(output.target, "index.html");
            assert_eq!(output.tokens, 3_892);
            assert_eq!(output.chars, 3_892 * 4);
            assert_eq!(output.tail, "renderer.render(scene, camera);");
            assert!(live.active);
            assert!(live.announce.is_none(), "a report clears the wait label");
        });
        store.apply(ended("call_1"));
        store.live.with(|live| {
            assert!(live.output.is_none(), "the call ended; its result is the row that follows");
        });
    }

    /// Progress belongs to the call that reported it: a new call starts with
    /// no report, so the previous file's token count never sits under the next
    /// file's name.
    #[test]
    fn progress_from_the_previous_call_does_not_leak_into_the_next() {
        let store = Store::new();
        store.apply(started("call_1", "drafting", Some(1), 512));
        store.apply(output_progress("call_1", "a.txt", 900, "old"));
        store.apply(ended("call_1"));
        store.apply(started("call_2", "drafting", Some(2), 512));
        store.live.with(|live| assert!(live.output.is_none(), "a new call starts blank"));
    }

    /// Two calls thinking in the same step stay two disclosures: closing the
    /// first must not swallow the second's text or merge the two.
    #[test]
    fn two_calls_keep_two_thoughts() {
        let mut live = Live::default();
        open_thought(&mut live, Some("call_1".into()), Some("drafting".into()), Some(1), Some(512), None, 1_000.0);
        push_reasoning(&mut live, "first", Some("call_1".into()), Some(1), 1_100.0);
        close_thought(&mut live, Some("call_1"), 1_200.0);
        open_thought(&mut live, Some("call_2".into()), Some("repairing".into()), Some(1), Some(512), None, 1_300.0);
        push_reasoning(&mut live, "second", Some("call_2".into()), Some(1), 1_400.0);
        close_thought(&mut live, Some("call_2"), 1_500.0);

        let kept = thoughts(&live);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].text, "first");
        assert_eq!(kept[1].text, "second");
        assert_eq!(kept[1].phase.as_deref(), Some("repairing"));
    }

    /// A reasoning delta without a call id (an old server) still lands in the
    /// open thought or opens one at the current phase and step.
    #[test]
    fn reasoning_without_a_call_id_still_attaches_to_a_thought() {
        let mut live = Live::default();
        live.phase = Some("planning".into());
        push_reasoning(&mut live, "old server thought", None, None, 1_000.0);
        close_thought(&mut live, None, 2_000.0);
        let kept = thoughts(&live);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].phase.as_deref(), Some("planning"));
    }

    /// A completed turn folds its whole stream - thoughts and rows in order -
    /// into the message, so the finished view is the same stream the reader
    /// watched.
    #[test]
    fn message_complete_keeps_the_stream_in_order() {
        let store = Store::new();
        store.apply(started("call_1", "planning", None, 768));
        store.apply(reasoning("call_1", None, "thinking"));
        store.apply(ended("call_1"));
        store.apply(ServerEvent::MessageComplete {
            message_id: "msg_1".into(),
            content: "done".into(),
            tokens_used: 1,
            duration_ms: 1,
            cancelled: false,
            paused: false,
            plan: None,
            plan_goal: None,
        });
        store.messages.with(|messages| {
            assert_eq!(messages.len(), 1);
            assert_eq!(messages[0].stream.len(), 2);
            match &messages[0].stream[0].entry {
                Entry::Thought(thought) => {
                    assert_eq!(thought.text, "thinking");
                    assert!(!thought.open, "a finished turn closes its thoughts");
                }
                other => panic!("wrong entry: {other:?}"),
            }
            match &messages[0].stream[1].entry {
                Entry::Text(text) => {
                    assert_eq!(text.text, "done");
                    assert!(!text.open);
                }
                other => panic!("wrong entry: {other:?}"),
            }
        });
    }

    /// A tool call and its result are one part: the row starts running, then
    /// the result fills the same row instead of adding a second one.
    #[test]
    fn a_tool_result_updates_its_call_row_in_place() {
        let store = Store::new();
        store.live.set(Live { active: true, ..Live::default() });
        store.apply(tool_call(1, "read a"));
        store.live.with(|live| {
            assert_eq!(live.stream.len(), 1);
            let Entry::Row(row) = &live.stream[0].entry else {
                panic!("a tool call must open a tool row");
            };
            assert_eq!(row.kind, RowKind::Tool);
            assert_eq!(row.success, None, "the part is still running");
            assert_eq!(row.detail, None);
        });
        store.apply(tool_result(1, "a ok"));
        store.live.with(|live| {
            assert_eq!(live.stream.len(), 1, "the result must not add another row");
            let Entry::Row(row) = &live.stream[0].entry else {
                panic!("the tool row must stay in place");
            };
            assert_eq!(row.content, "read a");
            assert_eq!(row.success, Some(true));
            assert_eq!(row.detail.as_deref(), Some("a ok"));
        });
    }

    /// The expanded view of a tool row is fed by what the event carried: the
    /// arguments from the call, and the raw result or error from the result.
    #[test]
    fn a_tool_row_keeps_its_arguments_and_raw_output() {
        let store = Store::new();
        store.live.set(Live { active: true, ..Live::default() });
        store.apply(ServerEvent::ProgressToolCall {
            content: "Run command: dir".into(),
            name: "shell".into(),
            args: serde_json::json!({ "command": "dir" }),
            step: Some(1),
        });
        store.apply(ServerEvent::ProgressToolResult {
            content: "Run command: dir".into(),
            tool: "shell".into(),
            success: false,
            result: None,
            error: Some("exit code 1".into()),
            document: None,
            change: None,
            step: Some(1),
        });
        store.live.with(|live| {
            let Entry::Row(row) = &live.stream[0].entry else {
                panic!("the tool row must stay in place");
            };
            assert_eq!(row.args.as_ref().and_then(|a| a.get("command")).and_then(|c| c.as_str()), Some("dir"));
            assert_eq!(row.error.as_deref(), Some("exit code 1"));
            assert_eq!(row.result, None);
            assert_eq!(row.success, Some(false));
        });
    }

    /// Answer tokens stream into a text part after the tool work, and the
    /// finished message keeps that same order without adding a second copy.
    #[test]
    fn answer_tokens_stream_into_the_timeline_after_the_tool() {
        let store = Store::new();
        store.live.set(Live { active: true, ..Live::default() });
        store.apply(tool_call(1, "read a"));
        store.apply(tool_result(1, "a ok"));
        for token in ["Hel", "lo"] {
            store.apply(ServerEvent::Token {
                token: token.into(),
                message_id: None,
                call_id: Some("call_answer".into()),
                step: None,
            });
        }
        store.live.with(|live| {
            assert_eq!(live.stream.len(), 2);
            match &live.stream[1].entry {
                Entry::Text(text) => {
                    assert_eq!(text.text, "Hello");
                    assert!(text.open);
                }
                other => panic!("wrong entry: {other:?}"),
            }
        });
        store.apply(ServerEvent::MessageComplete {
            message_id: "msg_1".into(),
            content: "Hello".into(),
            tokens_used: 2,
            duration_ms: 1,
            cancelled: false,
            paused: false,
            plan: None,
            plan_goal: None,
        });
        store.messages.with(|messages| {
            assert_eq!(messages[0].stream.len(), 2);
            let Entry::Text(text) = &messages[0].stream[1].entry else {
                panic!("the answer text must stay a text part");
            };
            assert_eq!(text.text, "Hello");
            assert!(!text.open);
        });
    }

    /// Hydration keeps stored thinking rows where they happened, between the
    /// tool rows of the step they belong to, instead of lifting them out.
    #[test]
    fn hydration_preserves_thought_and_row_order() {
        let store = Store::new();
        let rows = serde_json::json!([
            {"kind": "thinking", "content": "planned", "step_number": null},
            {"kind": "tool_call", "content": "read a", "tool_name": "read", "step_number": 1},
            {"kind": "tool_result", "content": "ok", "tool_name": "read", "success": true, "step_number": 1},
            {"kind": "thinking", "content": "drafted body", "step_number": 2},
            {"kind": "tool_call", "content": "write b", "tool_name": "write", "step_number": 2}
        ]);
        store.hydrate(vec![jynuu_protocol::StoredMessage {
            id: "msg_1".into(),
            session_id: "s".into(),
            role: "assistant".into(),
            content: "done".into(),
            plan: None,
            plan_goal: None,
            paused: false,
            steps: rows,
            created_at: String::new(),
        }]);
        store.messages.with(|messages| {
            let kinds: Vec<&str> = messages[0]
                .stream
                .iter()
                .map(|entry| match &entry.entry {
                    Entry::Thought(_) => "thought",
                    Entry::Text(_) => "text",
                    Entry::Row(row) => match row.kind {
                        RowKind::Tool => "tool",
                        _ => "row",
                    },
                })
                .collect();
            assert_eq!(kinds, vec!["thought", "tool", "thought", "tool", "text"]);
            let steps: Vec<Option<usize>> =
                messages[0].stream.iter().map(|entry| entry.step()).collect();
            assert_eq!(steps, vec![None, Some(1), Some(2), Some(2), None]);
            match &messages[0].stream[1].entry {
                Entry::Row(row) => {
                    assert_eq!(row.success, Some(true));
                    assert_eq!(row.detail.as_deref(), Some("ok"));
                }
                other => panic!("wrong entry: {other:?}"),
            }
        });
    }

    /// A paused turn reaches the transcript with its status, and a reloaded
    /// conversation keeps it: the header tag does not depend on the reply
    /// text.
    #[test]
    fn a_paused_turn_keeps_its_status_live_and_after_a_reload() {
        let store = Store::new();
        store.apply(ServerEvent::MessageComplete {
            message_id: "msg_1".into(),
            content: "Stopped after 4 of 4 model calls".into(),
            tokens_used: 1,
            duration_ms: 1,
            cancelled: false,
            paused: true,
            plan: None,
            plan_goal: None,
        });
        assert!(store.messages.with(|messages| messages[0].paused));

        store.hydrate(vec![jynuu_protocol::StoredMessage {
            id: "msg_2".into(),
            session_id: "s".into(),
            role: "assistant".into(),
            content: "Stopped after 4 of 4 model calls".into(),
            plan: None,
            plan_goal: None,
            paused: true,
            steps: serde_json::json!([]),
            created_at: String::new(),
        }]);
        assert!(store.messages.with(|messages| messages[0].paused));
    }

    // --- the to-do tracker --------------------------------------------------

    fn task_plan() -> Plan {
        Plan {
            goal: "do the thing".into(),
            steps: vec![
                PlanStep {
                    number: 1,
                    description: "first task".into(),
                    tool: None,
                    status: StepStatus::Done,
                    parent: None,
                    kind: jynuu_protocol::NodeKind::Branch,
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 2,
                    description: "read a".into(),
                    tool: Some("read".into()),
                    status: StepStatus::Done,
                    parent: Some(1),
                    depth: 1,
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 3,
                    description: "read b".into(),
                    tool: Some("read".into()),
                    status: StepStatus::Running,
                    parent: Some(1),
                    depth: 1,
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 4,
                    description: "answer".into(),
                    tool: None,
                    status: StepStatus::Pending,
                    ..PlanStep::default()
                },
            ],
            ..Plan::default()
        }
    }

    /// The dock button counts real work steps only: the answer step and a task
    /// heading are not to-dos, so `done/total` is 1/2 while the second call
    /// runs.
    #[test]
    fn the_todo_progress_counts_work_steps_only() {
        let plan = task_plan();
        let rows = todo_rows(&plan);
        let numbered: Vec<usize> = rows.iter().map(|row| row.step.number).collect();
        assert_eq!(numbered, vec![1, 2, 3], "the answer step is not a to-do");
        assert!(rows[0].group && !rows[0].counted);
        assert_eq!(rows[1].depth, 1);

        let progress = todo_progress(&plan);
        assert_eq!(progress.total, 2);
        assert_eq!(progress.done, 1);
        assert_eq!(progress.failed, 0);
    }

    /// A failed step is not done, and it is reported apart from done so the
    /// dock can show `1/2 · 1 failed` instead of silently reading 1/2.
    #[test]
    fn a_failed_step_is_counted_but_not_done() {
        let mut plan = plan(&[StepStatus::Done, StepStatus::Failed, StepStatus::Pending]);
        plan.steps[2].description = "answer".into();
        plan.steps[2].tool = None;
        plan.steps[2].status = StepStatus::Pending;
        let progress = todo_progress(&plan);
        assert_eq!(progress.total, 2);
        assert_eq!(progress.done, 1);
        assert_eq!(progress.failed, 1);
    }

    /// The active plan is the live turn's while it runs, and the newest stored
    /// plan once the turn has finished, so the dock does not vanish when the
    /// message lands.
    #[test]
    fn the_dock_follows_the_live_plan_then_the_latest_message() {
        let store = Store::new();
        assert!(active_plan(&store).is_none());

        let live_plan = plan(&[StepStatus::Running, StepStatus::Pending]);
        store.live.set(Live { active: true, plan: Some(live_plan.clone()), ..Live::default() });
        assert_eq!(active_plan(&store).map(|plan| plan.goal), Some("do the thing".into()));

        let stored = plan(&[StepStatus::Done, StepStatus::Pending]);
        store.live.set(Live::default());
        store.messages.set(vec![Message {
            id: "msg_1".into(),
            role: "assistant".into(),
            content: String::new(),
            plan: Some(stored.clone()),
            plan_goal: None,
            stream: Vec::new(),
            cancelled: false,
            paused: false,
            turn: 1,
        }]);
        let active = active_plan(&store).expect("the finished plan stays on the dock");
        assert_eq!(active.steps[0].status, StepStatus::Done);
    }

    // --- the thinking control ----------------------------------------------
    fn levels() -> Vec<ThinkingLevel> {
        vec![
            ThinkingLevel {
                id: "off".into(),
                name: "Off".into(),
                description: "No thinking at all.".into(),
                default: false,
            },
            ThinkingLevel {
                id: "low".into(),
                name: "Low".into(),
                description: "Brief thinking.".into(),
                default: false,
            },
            ThinkingLevel {
                id: "xhigh".into(),
                name: "Extra high".into(),
                description: "The most careful setting.".into(),
                default: true,
            },
        ]
    }

    /// Before the server answers, the trigger says what it is rather than
    /// showing an empty chip, and nothing is sent for the server to refuse.
    #[test]
    fn an_unbooted_window_neither_names_nor_sends_a_level() {
        assert_eq!(thinking_label(&[], ""), "Thinking");
        assert_eq!(thinking_id(&[], ""), None);
    }

    /// A chosen level is named as the server named it, so the menu and the
    /// engine cannot disagree about what "low" means.
    #[test]
    fn a_chosen_level_is_named_by_the_server() {
        let levels = levels();
        assert_eq!(thinking_label(&levels, "low"), "Low");
        assert_eq!(thinking_label(&levels, "off"), "Off");
        assert_eq!(thinking_id(&levels, "low"), Some("low".to_string()));
    }

    /// A level the server no longer offers must not be sent - the template
    /// raises on a value it does not know. The trigger falls back to the
    /// server's own default rather than naming something that cannot run.
    #[test]
    fn a_level_the_server_dropped_falls_back_to_its_default() {
        let levels = levels();
        assert_eq!(thinking_label(&levels, "turbo"), "Extra high");
        assert_eq!(thinking_id(&levels, "turbo"), Some("xhigh".to_string()));
        // Nothing chosen at all is the same case.
        assert_eq!(thinking_id(&levels, ""), Some("xhigh".to_string()));
    }

    /// A server that marks no default still yields something usable: the last
    /// level is the most careful one, which is the template's own default.
    #[test]
    fn a_list_with_no_marked_default_still_resolves() {
        let mut levels = levels();
        for level in &mut levels {
            level.default = false;
        }
        assert_eq!(thinking_id(&levels, "nope"), Some("xhigh".to_string()));
        assert_eq!(thinking_label(&levels, "nope"), "Extra high");
    }

    // --- dates -------------------------------------------------------------

    /// The rail groups by the reader's own calendar, so the boundary that
    /// matters is their local midnight rather than UTC's.
    #[test]
    fn a_conversation_is_bucketed_against_local_midnight() {
        let midnight = 1_000_000.0;
        let hour = 3_600_000.0;
        let day = 24.0 * hour;

        assert_eq!(bucket_for(midnight + hour, midnight), "Today");
        assert_eq!(bucket_for(midnight, midnight), "Today");
        assert_eq!(bucket_for(midnight - 1.0, midnight), "Yesterday");
        assert_eq!(bucket_for(midnight - day + 1.0, midnight), "Yesterday");
        assert_eq!(bucket_for(midnight - day - 1.0, midnight), "Previous 7 days");
        assert_eq!(bucket_for(midnight - 6.0 * day, midnight), "Previous 7 days");
        assert_eq!(bucket_for(midnight - 7.0 * day - 1.0, midnight), "Older");
    }

    /// The coarsest unit that still says something: "just now" beats "0m ago",
    /// and a week-old row does not claim to be hours old.
    #[test]
    fn a_relative_time_uses_the_coarsest_useful_unit() {
        let now = 1_000_000_000.0;
        assert_eq!(relative_time(now, now), "just now");
        assert_eq!(relative_time(now - 59_000.0, now), "just now");
        assert_eq!(relative_time(now - 60_000.0, now), "1m ago");
        assert_eq!(relative_time(now - 3_599_000.0, now), "59m ago");
        assert_eq!(relative_time(now - 3_600_000.0, now), "1h ago");
        assert_eq!(relative_time(now - 86_400_000.0, now), "1d ago");
        assert_eq!(relative_time(now - 8.0 * 86_400_000.0, now), "8d ago");
    }

    /// A clock skew that puts the stamp in the future must not print a negative
    /// age.
    #[test]
    fn a_future_timestamp_reads_as_just_now() {
        let now = 1_000_000.0;
        assert_eq!(relative_time(now + 60_000.0, now), "just now");
    }

    // --- workspace_label --------------------------------------------------

    #[test]
    fn a_workspace_label_is_the_last_segment() {
        assert_eq!(workspace_label("/home/me/project"), "project");
        assert_eq!(workspace_label("C:\\Users\\me\\work"), "work");
        assert_eq!(workspace_label("/home/me/project/"), "project");
        assert_eq!(workspace_label("C:\\Users\\me\\work\\"), "work");
    }

    /// A drive root keeps its colon instead of collapsing to nothing, which is
    /// what a naive `rsplit` on a trailing separator produced.
    #[test]
    fn a_drive_root_keeps_its_colon() {
        assert_eq!(workspace_label("C:\\"), "C:");
        assert_eq!(workspace_label("C:/"), "C:");
    }

    #[test]
    fn an_empty_workspace_path_is_itself() {
        assert_eq!(workspace_label(""), "");
    }

    // --- ordered_rows -----------------------------------------------------

    /// The rule the function exists for: the wire delivers a note *before* its
    /// step's result row, so arrival order draws the sentence above the action
    /// it describes. The note belongs after its step.
    #[test]
    fn a_note_is_placed_after_the_actions_of_the_step_it_names() {
        let rows = vec![
            row(RowKind::Note, "reading it", Some(1)),
            row(RowKind::ToolCall, "read", Some(1)),
            row(RowKind::ToolResult, "done", Some(1)),
        ];
        let ordered = ordered_rows(&rows);
        let kinds: Vec<RowKind> = ordered.iter().map(|row| row.kind).collect();
        assert_eq!(
            kinds,
            vec![RowKind::ToolCall, RowKind::ToolResult, RowKind::Note],
            "the note follows the step it describes"
        );
    }

    #[test]
    fn a_note_with_no_matching_step_goes_to_the_end() {
        let rows = vec![
            row(RowKind::Note, "orphan", Some(9)),
            row(RowKind::ToolResult, "done", Some(1)),
        ];
        let ordered = ordered_rows(&rows);
        assert_eq!(ordered.last().unwrap().content, "orphan");
    }

    #[test]
    fn rows_without_notes_keep_their_order() {
        let rows = vec![
            row(RowKind::ToolCall, "a", Some(1)),
            row(RowKind::ToolResult, "b", Some(1)),
            row(RowKind::Change, "c", Some(2)),
        ];
        let ordered = ordered_rows(&rows);
        let contents: Vec<&str> = ordered.iter().map(|row| row.content.as_str()).collect();
        assert_eq!(contents, vec!["a", "b", "c"]);
    }

    #[test]
    fn ordering_no_rows_is_no_rows() {
        assert!(ordered_rows(&[]).is_empty());
    }

    /// Two notes for one step both land after it, and a note for a later step
    /// does not jump ahead of an earlier step's actions.
    #[test]
    fn several_notes_keep_their_relative_order() {
        let rows = vec![
            row(RowKind::Note, "first", Some(1)),
            row(RowKind::Note, "second", Some(1)),
            row(RowKind::ToolResult, "done", Some(1)),
        ];
        let ordered = ordered_rows(&rows);
        let contents: Vec<&str> = ordered.iter().map(|row| row.content.as_str()).collect();
        assert_eq!(contents, vec!["done", "first", "second"]);
    }

    // --- PlanOutcome ------------------------------------------------------

    #[test]
    fn a_finished_plan_is_clean() {
        let outcome = PlanOutcome::of(&plan(&[StepStatus::Done, StepStatus::Done]));
        assert_eq!(outcome.total, 2);
        assert_eq!(outcome.done, 2);
        assert!(outcome.is_clean());
        assert_eq!(outcome.verdict(), "done");
    }

    /// A task node owns steps; it is not one. Counting it said "3 steps" for a
    /// task and two calls, and its pending mark read as work that never ran.
    #[test]
    fn a_task_node_is_not_counted_as_a_step() {
        let mut with_task = plan(&[StepStatus::Done, StepStatus::Done]);
        with_task.steps.insert(
            0,
            PlanStep {
                number: 1,
                description: "task one".to_string(),
                kind: jynuu_protocol::NodeKind::Branch,
                ..PlanStep::default()
            },
        );
        with_task.renumber();
        let outcome = PlanOutcome::of(&with_task);
        assert_eq!(outcome.total, 2);
        assert_eq!(outcome.never_ran, 0);
        assert_eq!(outcome.verdict(), "done");
    }

    /// A failure outranks everything else, so a turn that went wrong cannot
    /// read as merely unfinished.
    #[test]
    fn a_failure_is_the_verdict_even_when_steps_never_ran() {
        let outcome = PlanOutcome::of(&plan(&[
            StepStatus::Done,
            StepStatus::Failed,
            StepStatus::Pending,
        ]));
        assert_eq!(outcome.failed, 1);
        assert_eq!(outcome.never_ran, 1);
        assert!(!outcome.is_clean());
        assert_eq!(outcome.verdict(), "failed");
    }

    #[test]
    fn a_stopped_turn_reads_as_interrupted() {
        let outcome = PlanOutcome::of(&plan(&[StepStatus::Done, StepStatus::Running]));
        assert_eq!(outcome.interrupted, 1);
        assert_eq!(outcome.verdict(), "interrupted");
    }

    /// `Skipped` and `Superseded` are retired, not unfinished: a step dropped
    /// as unrunnable must not make a clean turn look incomplete, and a step a
    /// re-plan replaced is counted apart.
    #[test]
    fn a_skipped_step_is_retired_and_a_superseded_one_is_replaced() {
        let skipped = PlanOutcome::of(&plan(&[StepStatus::Done, StepStatus::Skipped]));
        assert_eq!(skipped.never_ran, 1, "skipped counts as never run");
        assert_eq!(skipped.verdict(), "incomplete");

        let replaced = PlanOutcome::of(&plan(&[StepStatus::Done, StepStatus::Superseded]));
        assert_eq!(replaced.replaced, 1);
        assert_eq!(replaced.never_ran, 0, "a replaced step is not unfinished");
        assert!(
            replaced.is_clean(),
            "a re-plan that superseded a step still finished cleanly"
        );
    }

    #[test]
    fn an_empty_plan_is_clean_and_done() {
        let outcome = PlanOutcome::of(&plan(&[]));
        assert_eq!(outcome.total, 0);
        assert!(outcome.is_clean());
        assert_eq!(outcome.verdict(), "done");
    }

    // --- ModelChoice::label ----------------------------------------------

    #[test]
    fn a_running_model_offers_no_action() {
        let choice = ModelChoice {
            path: "/models/x.gguf".into(),
            name: "Qwen4-35B-A3B-UD-Q4_K_M".into(),
            quant: Some("UD-Q4_K_M".into()),
            selected: true,
            downloadable: false,
            ..ModelChoice::default()
        };
        assert_eq!(choice.action(), "Running");
        assert_eq!(
            choice.row_action(),
            RowAction::Nothing,
            "re-choosing the running file is not a reload"
        );
    }

    /// The reported bug, stated as a rule: a file that is on disk and is not
    /// the one running is a click that loads it. Nothing about "the preferred
    /// file" may make a row report otherwise - that made the picker answer
    /// every click with nothing while the header said no model was loaded.
    #[test]
    fn a_file_on_disk_that_is_not_running_is_a_click_that_loads() {
        let choice = ModelChoice {
            path: "/models/qwen.gguf".into(),
            name: "Qwen4 35B A3B".into(),
            selected: false,
            downloadable: false,
            ..ModelChoice::default()
        };
        assert_eq!(choice.row_action(), RowAction::Load);
        assert_eq!(choice.action(), "Load");
    }

    #[test]
    fn a_model_on_disk_offers_a_load() {
        let choice = ModelChoice {
            path: "/models/x.gguf".into(),
            name: "some-model".into(),
            quant: None,
            selected: false,
            downloadable: false,
            ..ModelChoice::default()
        };
        assert_eq!(choice.action(), "Load");
    }

    #[test]
    fn a_model_that_is_missing_offers_a_download() {
        let choice = ModelChoice {
            path: String::new(),
            name: "some-model".into(),
            quant: Some("UD-Q4_K_M".into()),
            selected: false,
            downloadable: true,
            ..ModelChoice::default()
        };
        assert_eq!(choice.action(), "Download");
        assert_eq!(
            choice.row_action(),
            RowAction::Download,
            "a file that is not there is fetched, not loaded"
        );
    }

    /// A download row says what it weighs before it starts: 35 GB is a
    /// decision, and the picker is where it is made.
    #[test]
    fn a_download_row_states_its_size_in_the_units_a_person_reads() {
        let choice = ModelChoice {
            name: "Qwen4 35B A3B".into(),
            downloadable: true,
            model: Some("qwen4-35b-a3b".into()),
            bytes: Some(35_184_587_040),
            ..ModelChoice::default()
        };
        assert_eq!(choice.size_label(), "35.2 GB");
        assert_eq!(ModelChoice::default().size_label(), "");
    }

    // --- deserialization --------------------------------------------------

    /// The socket and the REST route must agree on the shape. A field the
    /// server stops sending has to default rather than fail the whole event.
    /// A cancelled transfer is stopped, not failed: the bar stays to offer
    /// Resume, and the trigger says "Download paused" rather than "Downloading".
    #[test]
    fn a_cancelled_download_keeps_its_progress_for_resume() {
        let store = Store::new();
        store.apply(ServerEvent::ModelDownload {
            state: "progress".into(),
            downloaded: 4_000,
            total: Some(10_000),
            message: None,
            model: Some("qwen4-35b-a3b".into()),
            file: Some("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".into()),
        });
        assert!(store.download.with(|state| state.downloading));

        store.apply(ServerEvent::ModelDownload {
            state: "cancelled".into(),
            downloaded: 4_000,
            total: Some(10_000),
            message: None,
            model: Some("qwen4-35b-a3b".into()),
            file: None,
        });
        let state = store.download.get();
        assert_eq!(state.state, "cancelled");
        assert!(!state.downloading, "a cancelled transfer is no longer running");
        assert_eq!(state.downloaded, 4_000, "what arrived stays for the resume");
        assert_eq!(state.model.as_deref(), Some("qwen4-35b-a3b"));
        assert!(store.error.get_untracked().is_none(), "cancel is not an error");
    }

    #[test]
    fn a_download_state_deserializes_without_its_optional_fields() {
        let state: DownloadState =
            serde_json::from_str(r#"{"state":"progress","downloading":true,"downloaded":10}"#)
                .expect("optional fields default");
        assert_eq!(state.state, "progress");
        assert!(state.downloading);
        assert_eq!(state.downloaded, 10);
        assert!(state.total.is_none());
        assert!(state.message.is_none());
        assert!(state.model.is_none());
        assert!(state.file.is_none());
    }

    #[test]
    fn a_model_choice_deserializes_without_its_optional_fields() {
        let choice: ModelChoice =
            serde_json::from_str(r#"{"path":"p","name":"n"}"#).expect("optional fields default");
        assert_eq!(choice.path, "p");
        assert!(choice.quant.is_none());
        assert!(!choice.selected);
        assert!(!choice.downloadable);
        assert!(choice.model.is_none());
        assert!(choice.bytes.is_none());
    }

    /// The catalogue id and the size ride the row, so a download can ask for
    /// the model it belongs to rather than for "the model".
    #[test]
    fn a_model_choice_carries_the_catalogue_id_and_its_size() {
        let choice: ModelChoice = serde_json::from_str(
            r#"{"path":"p","name":"Qwen4 35B A3B","downloadable":true,"model":"qwen4-35b-a3b","bytes":35184587040}"#,
        )
        .expect("the row carries what a download needs");
        assert_eq!(choice.model.as_deref(), Some("qwen4-35b-a3b"));
        assert_eq!(choice.size_label(), "35.2 GB");
    }

    #[test]
    fn an_empty_files_view_defaults_to_no_entries() {
        let view: FilesView = serde_json::from_str("{}").expect("defaults");
        assert!(view.entries.is_empty());
        assert_eq!(view.path, "");
    }

    /// The bar's line has to say how much is left, because that is the question
    /// a reader asks before clicking Resume: is this nearly done or barely
    /// started?
    #[test]
    fn a_run_offer_says_what_is_left_to_do() {
        let offer: RunOffer = serde_json::from_str(
            r#"{"resumable":true,"run_id":"run_1","status":"stopped",
                "goal":"Append the review line to every markdown file in docs",
                "message":"append \"Reviewed by QA.\" to every .md file in docs",
                "done":12,"failed":1,"total":24}"#,
        )
        .expect("the offer deserializes");
        assert!(offer.resumable);
        let summary = offer.summary();
        assert!(summary.contains("12/24"), "{summary}");
        assert!(
            summary.contains("12 to go"),
            "a failed job is still work left, because a resume retries it: {summary}"
        );
        assert!(summary.contains("1 failed"), "{summary}");
        assert!(summary.contains("Append the review line"), "the goal, not the words: {summary}");
    }

    /// A run whose plan had no goal falls back to the request, because an empty
    /// bar names nothing and the reader cannot tell what they would continue.
    #[test]
    fn a_run_offer_without_a_goal_names_the_request() {
        let offer: RunOffer = serde_json::from_str(
            r#"{"resumable":true,"message":"tidy the build scripts","done":0,"total":3}"#,
        )
        .expect("the offer deserializes");
        assert!(offer.summary().contains("tidy the build scripts"));
    }

    /// Nothing to resume is the ordinary answer, and it must deserialize rather
    /// than fail: the composer asks after every turn.
    #[test]
    fn a_finished_conversation_says_there_is_nothing_to_resume() {
        let offer: RunOffer = serde_json::from_str(r#"{"resumable":false}"#)
            .expect("a refusal is a well-formed answer");
        assert!(!offer.resumable);
        assert_eq!(offer.done, 0);
    }

    #[test]
    fn context_controls_events_update_usage_memory_and_compaction() {
        let store = Store::new();
        let usage = ContextUsage {
            engine_revision: 3,
            window: 32_768,
            input: 8_192,
            generation_reserved: 6_144,
            margin: 2_048,
            target: 16_000,
            headroom: 16_384,
            tokens_by_layer: vec![jynuu_protocol::ContextLayer {
                name: "system".into(),
                tokens: 900,
            }],
            count_method: "exact".into(),
            checkpoint_revision: 4,
            recovered: false,
            reason: "within target".into(),
            stale: false,
            pending: Some("compact".into()),
        };
        store.apply(ServerEvent::ContextUsage { usage: usage.clone() });
        let held = store.context_usage.get().expect("usage is kept");
        assert_eq!(held.input, 8_192);
        assert_eq!(held.pending.as_deref(), Some("compact"));

        store.apply(ServerEvent::ContextCompacted {
            session_id: "ses_1".into(),
            reason: "manual".into(),
            message: "Compacted session memory at revision 4: kept 2 constraint(s).".into(),
            changed: true,
            usage: ContextUsage { pending: None, stale: true, ..usage.clone() },
        });
        assert_eq!(
            store.context_usage.get().unwrap().checkpoint_revision,
            4
        );
        assert!(store
            .last_compaction
            .get()
            .unwrap_or_default()
            .contains("kept 2 constraint(s)"));

        store.apply(ServerEvent::MemoryUpdated {
            session_id: "ses_1".into(),
            entries: vec![MemoryEntry {
                entry_id: "msg_1#e0".into(),
                text: "No new dependencies".into(),
                kind: "constraint".into(),
                pinned: true,
                forgotten: false,
            }],
            message: "Pinned \"No new dependencies\".".into(),
        });
        let entries = store.memory.get();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].pinned);

        store.apply(ServerEvent::ContextNote {
            session_id: "ses_1".into(),
            note: Some(OptionalContextNote {
                checkpoint_revision: 4,
                text: "notes.txt was the file under review".into(),
                sources: vec!["notes.txt".into()],
            }),
            message: "note stored".into(),
        });
        let note = store.context_note.get().unwrap_or_default();
        assert!(note.contains("notes.txt was the file under review"));
        assert!(note.contains("sources: notes.txt"));

        store.clear_conversation();
        assert!(store.memory.get().is_empty());
        assert!(store.context_usage.get().is_none());
        assert!(store.last_compaction.get().is_none());
    }
}
