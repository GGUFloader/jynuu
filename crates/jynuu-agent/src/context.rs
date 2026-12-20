//! What one call is allowed to see, as layers with different lifetimes.
//!
//! - **A - identity**: the system prompt and the tool list. It travels as the
//!   system message, because this engine's chat template refuses one anywhere
//!   else. Never masked.
//! - **B - run state**: the request, the goal, what the answer must cover. Never
//!   masked; it is what the run is for.
//! - **C - observations**: the evidence page below. Masked, in epochs.
//! - **D - notices**: the recitation and the instruction for this call. Built
//!   per call, never stored.
//!
//! Fixed order, A to D, because the stable prefix is the engine's cache prefix.
//!
//! The page itself follows DeepSeek's Super-agent rule: treat the context
//! window as a cache, inline what is near, spill what is far, and leave a way
//! back to everything spilled. This module is that policy for the evidence
//! handed to an answer call, plus the masking window (`docs/AGENT.md`) - and
//! the two rules that make masking safe: it happens once per epoch, and it
//! never hides a failure.

pub mod artifact;
pub mod budget;
pub mod checkpoint;
pub mod compaction;
pub mod compress;
pub mod pack;

use jynuu_core::config::{
    EVIDENCE_BUDGET_CHARS, EVIDENCE_PAGE_MAX_TOKENS, EVIDENCE_PAGE_TOKENS,
    MASK_EPOCH_TOKEN_FRACTION, MASK_WINDOW_TURNS, RECITATION_CHARS,
};
use jynuu_core::json::{clip, clip_ends};
use jynuu_protocol::{PlanStep, StepStatus};
use std::collections::HashMap;

/// How much of a result can be shown again, in lines, when it is a file.
///
/// A step's stored result is capped at `STEP_RESULT_STORE_CHARS`, so the true
/// size of a read has to come from the file itself - otherwise the page would
/// claim a 12,000-character file is 8,000 characters long and the pointer would
/// point at a line that does not exist.
const MAX_MEASURE_BYTES: u64 = 2 * 1024 * 1024;

/// Where a result came from, which decides whether it can be read again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// A workspace file: `read(path, offset)` reaches the rest.
    File,
    /// Anything else - a command, a search, a document extraction. Its full
    /// text is not on disk under a line address, so the page must not promise
    /// that it can be resumed.
    Other,
}

/// One finished step, reduced to what a page needs: a digest, its true size,
/// and where the reader would continue.
#[derive(Debug, Clone)]
pub struct Observation {
    pub step: usize,
    pub description: String,
    pub tool: String,
    pub target: String,
    pub source: Source,
    pub total_chars: usize,
    pub total_lines: usize,
    pub digest: String,
    pub failed: bool,
    /// The task (branch step number) this observation belongs to, when any.
    pub task: Option<usize>,
    /// A closed task's one-line digest rather than a step result.
    pub is_digest: bool,
    /// The exact anchor a failed edit named, kept beside its error.
    pub anchor: Option<String>,
    /// Opaque handle to the captured artifact when this result was clipped.
    pub artifact: Option<String>,
    /// 1-based line number of the first line of `digest` (a partial file read
    /// starts at `offset`, not at line 1).
    pub first_line: usize,
}

impl Observation {
    /// A step that ran. Its true size is measured from the file when the tool
    /// read one, and from the stored result otherwise.
    pub fn done(step: &PlanStep, workspace: &std::path::Path) -> Self {
        let tool = step.tool.clone().unwrap_or_else(|| "answer".into());
        let target = step
            .parameters
            .get("path")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| tool.clone());
        let digest = step.result.clone().unwrap_or_default();
        let stored_chars = digest.chars().count();
        let stored_lines = digest.lines().count();
        let first_line = step
            .parameters
            .get("offset")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(1)
            .max(1) as usize;

        let measured = if tool == "read" {
            measure(&target, workspace)
        } else {
            None
        };
        let (source, total_chars, total_lines) = match measured {
            Some((chars, lines)) => (Source::File, chars, lines),
            None => (Source::Other, stored_chars, stored_lines),
        };
        Self {
            step: step.number,
            description: step.description.clone(),
            tool,
            target,
            source,
            total_chars,
            total_lines,
            digest,
            failed: false,
            task: None,
            is_digest: false,
            anchor: None,
            artifact: None,
            first_line,
        }
    }

    /// A step that failed. It is evidence too: a turn that could not do
    /// something has to say so, and the answer call is the one that says it.
    ///
    /// The target is the path when the call named one, because a failure line
    /// that says only "write" does not tell the reader which file is still
    /// wrong.
    pub fn failed(step: &PlanStep) -> Self {
        let tool = step.tool.clone().unwrap_or_else(|| "answer".into());
        let target = step
            .parameters
            .get("path")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| tool.clone());
        let anchor = step
            .parameters
            .get("oldString")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(|text| clip(text, 200));
        Self {
            step: step.number,
            description: step.description.clone(),
            tool: tool.clone(),
            target,
            source: Source::Other,
            total_chars: 0,
            total_lines: 0,
            digest: format!(
                "FAILED: {}",
                step.error.as_deref().unwrap_or("no reason was recorded")
            ),
            failed: true,
            task: None,
            is_digest: false,
            anchor,
            artifact: None,
            first_line: 1,
        }
    }

    /// True when the digest is smaller than what the step actually produced.
    fn is_clipped(&self) -> bool {
        self.total_chars > self.digest.chars().count()
    }

    fn render(&self, allowance: usize) -> String {
        let header = format!(
            "### Step {}: {} [{}]{}",
            self.step,
            self.description,
            self.tool,
            if self.failed { " FAILED" } else { "" }
        );
        let room = allowance.saturating_sub(header.chars().count() + 160).max(120);
        let digest = match self.source {
            Source::File => clip(&self.digest, room),
            // A command's failure is usually at the end, so a long result keeps
            // both ends instead of only its first lines.
            Source::Other => clip_ends(&self.digest, room),
        };
        let mut out = format!("{header}\n{}\n", digest.trim_end());
        if let Some(anchor) = &self.anchor {
            out.push_str(&format!("anchor: {anchor}\n"));
        }
        if self.is_clipped() {
            out.push_str(&self.pointer(&digest));
            out.push('\n');
        }
        out
    }

    /// The read pointer: how big the thing is, how much was shown, and the
    /// exact call that reaches the rest. This is the "continuation entry" that
    /// makes a truncation restorable instead of lossy.
    fn pointer(&self, digest: &str) -> String {
        // `clip` appends a `\n...[truncated]` marker, which is not a source
        // line. Count lines in the real body: 20 whole lines from line 121 end
        // before line 141; a cut mid-line resumes at that same line, not past
        // the rest of it.
        let body = digest.strip_suffix("\n...[truncated]").unwrap_or(digest);
        let next_line = self.first_line + body.matches('\n').count();
        let shown = body.lines().count();
        let handle = self
            .artifact
            .as_deref()
            .map(|handle| format!("; or read artifact handle \"{handle}\" by byte offset"))
            .unwrap_or_default();
        match self.source {
            Source::File if self.total_lines > shown => format!(
                "({} chars, {} lines; showing from line {} ({} lines). \
                 Continue: read(path=\"{}\", offset={}){handle})",
                self.total_chars,
                self.total_lines,
                self.first_line,
                shown,
                self.target,
                next_line
            ),
            Source::File => format!(
                "({} chars, {} lines; {} shown, the rest is mid-line and not addressable. \
                 Read it again if you need the tail{handle})",
                self.total_chars,
                self.total_lines,
                digest.chars().count()
            ),
            Source::Other => format!(
                "({} chars; {} shown. This result is not a file, so it cannot be \
                 resumed by line - run a narrower command or read the source directly{handle}.)",
                self.total_chars,
                digest.chars().count()
            ),
        }
    }

    /// One line, for a result that did not fit at all.
    fn stub(&self) -> String {
        let handle = self
            .artifact
            .as_deref()
            .map(|handle| format!("; artifact handle \"{handle}\""))
            .unwrap_or_default();
        match self.source {
            Source::File => format!(
                "[step {}] {} {} - {} chars, {} lines{handle}. Continue: read(path=\"{}\", offset={})",
                self.step,
                self.tool,
                self.target,
                self.total_chars,
                self.total_lines,
                self.target,
                self.first_line
            ),
            Source::Other => format!(
                "[step {}] {} - {} chars (not shown; not a file, so not resumable{handle})",
                self.step, self.tool, self.total_chars
            ),
        }
    }

    /// A closed node, as the one line it leaves behind.
    ///
    /// This is what a later task reads instead of that task's raw results: the
    /// shape of the work, what it produced, what its probe saw and what failed
    /// - and none of the text, which is the whole point.
    pub fn digest(node: usize, line: String) -> Self {
        Self {
            step: node,
            description: "an earlier task".into(),
            tool: "task".into(),
            target: "task".into(),
            source: Source::Other,
            total_chars: line.chars().count(),
            total_lines: 1,
            digest: line,
            failed: false,
            task: Some(node),
            is_digest: true,
            anchor: None,
            artifact: None,
            first_line: 1,
        }
    }
}

/// What one call may see.
///
/// The scoping rule (`docs/AGENT.md`): a node sees its own results, and the
/// results of the nodes it declares a dependency on. Everything else arrives as
/// the closed node's digest line, because four tasks sharing one context is
/// only possible if the earlier three are one line each.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    /// The task this call serves, by step number. `None` at the top level,
    /// where nothing is narrowed and the whole page is still the whole page.
    pub node: Option<usize>,
    /// Tasks whose raw results this call may read because its own parameters
    /// name one of their steps.
    pub depends: Vec<usize>,
    /// The exact steps whose results this call names (`STEP_<n>.result`). Only
    /// these steps stay raw from a depended task; its other results are
    /// replaced by the task's digest line.
    pub references: Vec<usize>,
}

/// The task a call at `index` serves: the branch at the top of the step's
/// chain, or `None` when the step is not under one.
///
/// `None` is not a failure - a flat plan has no tasks, and a flat plan keeps
/// the masking window it always had.
pub fn node_of(plan: &jynuu_protocol::Plan, index: usize) -> Option<usize> {
    let step = plan.steps.get(index)?;
    task_of(plan, step.number)
}

/// The task root a step belongs to, when that root is a branch.
fn task_of(plan: &jynuu_protocol::Plan, step_number: usize) -> Option<usize> {
    let root = plan.root_of(step_number)?;
    let node = plan.steps.iter().find(|candidate| candidate.number == root)?;
    node.is_branch().then_some(root)
}

/// The scope of the call that runs step `index`.
pub fn scope_of(plan: &jynuu_protocol::Plan, index: usize) -> Scope {
    let node = node_of(plan, index);
    let mut depends: Vec<usize> = Vec::new();
    let mut references: Vec<usize> = Vec::new();
    if let Some(step) = plan.steps.get(index) {
        for number in crate::bindings::references_in(&step.parameters) {
            if plan.steps.iter().any(|candidate| candidate.number == number)
                && !references.contains(&number)
            {
                references.push(number);
            }
            let Some(root) = plan.root_of(number) else {
                continue;
            };
            let is_task = plan
                .steps
                .iter()
                .any(|candidate| candidate.number == root && candidate.is_branch());
            if is_task && Some(root) != node && !depends.contains(&root) {
                depends.push(root);
            }
        }
    }
    Scope {
        node,
        depends,
        references,
    }
}

/// Read a file's true size, if it is small enough to be worth measuring.
fn measure(target: &str, workspace: &std::path::Path) -> Option<(usize, usize)> {
    let path = crate::tools::sandbox::resolve_workspace(workspace, target).ok()?;
    let size = std::fs::metadata(&path).ok()?.len();
    if size > MAX_MEASURE_BYTES {
        return None;
    }
    let text = std::fs::read_to_string(&path).ok()?;
    Some((text.chars().count(), text.lines().count()))
}

/// Render the evidence page.
///
/// The page is packed by `context::pack`: candidate blocks are built first,
/// required content (failures, exact anchors, named dependencies) is reserved,
/// then optional blocks are spent by priority inside the target, with a
/// bounded file index and a pointer for everything that did not fit. This
/// wrapper keeps the legacy character budget signature for callers that still
/// pass one; the page itself is measured in tokens.
pub fn render_page(observations: &[Observation], budget: usize) -> String {
    if observations.is_empty() || budget == 0 {
        return String::new();
    }
    let tokens = budget.div_ceil(compress::CHARS_PER_TOKEN);
    let envelope = budget::Envelope {
        margin: 0,
        max_input: tokens.max(EVIDENCE_PAGE_MAX_TOKENS),
        target: tokens,
    };
    pack_page(observations, &envelope, budget)
}

/// The production evidence page: the configured token target and hard ceiling.
pub fn evidence_page(observations: &[Observation]) -> String {
    if observations.is_empty() {
        return String::new();
    }
    let envelope = budget::Envelope {
        margin: 0,
        max_input: EVIDENCE_PAGE_MAX_TOKENS,
        target: EVIDENCE_PAGE_TOKENS,
    };
    pack_page(observations, &envelope, EVIDENCE_BUDGET_CHARS)
}

fn pack_page(observations: &[Observation], envelope: &budget::Envelope, fallback_chars: usize) -> String {
    let candidates = pack::candidates_from_observations(observations);
    match pack::pack(
        pack::CallKind::Answer,
        &Scope::default(),
        None,
        envelope,
        &candidates,
    ) {
        Ok(packet) => packet.text,
        // Required evidence alone could not fit the page ceiling. Keep the
        // failure lines, clipped to the legacy budget, rather than losing the
        // stopping signal.
        Err(_) => {
            let mut out = String::new();
            for observation in observations.iter().filter(|item| item.failed) {
                let line = failure_line(observation);
                if out.chars().count() + line.chars().count() + 1 > fallback_chars {
                    break;
                }
                out.push_str(&line);
                out.push('\n');
            }
            clip(&out, fallback_chars)
        }
    }
}

/// The evidence page, with everything before the masking window folded away.
///
/// Two things survive masking: the *shape* of the work (which tools ran, how
/// often, how many failed) and every failure itself, line by line. A failure is
/// the stopping signal - a run that forgets one repeats the step it already
/// failed at, which is the loop masking exists to prevent.
pub fn mask(observations: &[Observation], start: usize, budget: usize) -> String {
    let split = start.min(observations.len());
    let (older, window) = observations.split_at(split);
    mask_parts(older, window, budget)
}

/// The same masked page, with the band selected by stable step numbers rather
/// than vector positions. A scoped call's observation list is filtered, so an
/// index into it would point at a different step for the same epoch.
pub fn mask_covered(
    observations: &[Observation],
    covered: &std::collections::BTreeSet<usize>,
) -> String {
    let older: Vec<Observation> = observations
        .iter()
        .filter(|observation| covered.contains(&observation.step))
        .cloned()
        .collect();
    let window: Vec<Observation> = observations
        .iter()
        .filter(|observation| !covered.contains(&observation.step))
        .cloned()
        .collect();
    let mut page = masked_head(&older);
    page.push_str(&evidence_page(&window));
    page
}

fn masked_head(older: &[Observation]) -> String {
    let mut page = String::new();
    if !older.is_empty() {
        page.push_str(&fold_line(older));
        page.push('\n');
        for failed in older.iter().filter(|item| item.failed) {
            page.push_str(&failure_line(failed));
            page.push('\n');
        }
        page.push('\n');
    }
    page
}

fn mask_parts(older: &[Observation], window: &[Observation], budget: usize) -> String {
    let mut page = masked_head(older);
    page.push_str(&render_page(window, budget.saturating_sub(page.chars().count())));
    page
}

/// The one line that stands in for the masked band. It keeps the tool names and
/// their counts - enough to know what kind of work happened - and drops the
/// outputs, which is the whole point.
fn fold_line(older: &[Observation]) -> String {
    let mut tools: Vec<(String, usize)> = Vec::new();
    for observation in older {
        match tools.iter_mut().find(|(name, _)| name == &observation.tool) {
            Some((_, count)) => *count += 1,
            None => tools.push((observation.tool.clone(), 1)),
        }
    }
    let failed = older.iter().filter(|item| item.failed).count();
    let listed = if failed == 0 {
        String::new()
    } else {
        format!(", {failed} failed and each is listed below")
    };
    format!(
        "[{} earlier step(s) masked: {}{listed}]",
        older.len(),
        tools
            .iter()
            .map(|(name, count)| format!("{name} x{count}"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// One failed step, kept verbatim: tool, argument, status and reason.
fn failure_line(observation: &Observation) -> String {
    let reason = observation.digest.trim_start_matches("FAILED: ");
    let mut line = format!(
        "[step {}] {}({}) -> FAILED: {reason}",
        observation.step, observation.tool, observation.target
    );
    if let Some(anchor) = &observation.anchor {
        line.push_str(&format!(" (anchor: {anchor})"));
    }
    line
}

/// One call's user turn, as layers B, C and D.
///
/// A is the system message and is not here: the chat template refuses a system
/// message anywhere but first, so it cannot be part of a string built after the
/// history. The order below is the order the model reads, and B is first
/// because it is the part that does not change between the calls of one turn -
/// which is what makes the prefix a cache prefix.
pub struct Layers<'a> {
    /// B - the request, the goal, what this answer must cover.
    pub state: &'a str,
    /// C - the masked evidence page.
    pub observations: &'a str,
    /// D - the recitation and this call's instruction.
    pub notices: &'a str,
}

impl Layers<'_> {
    pub fn render(&self) -> String {
        let mut out = String::new();
        for part in [self.state, self.observations, self.notices] {
            if part.trim().is_empty() {
                continue;
            }
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(part.trim_end());
        }
        out
    }
}

/// Where the masking window currently starts, and how long it has been there.
///
/// The boundary moves once per epoch, not once per call. Moving it every step
/// would rewrite the head of the evidence on every call, so the engine would
/// re-read a prefix it had already cached - a prefill cost larger than the
/// tokens the window saves.
#[derive(Debug, Clone, Default)]
pub struct Epoch {
    /// Step numbers in the masked band. Keyed by step number, not vector
    /// position, so a scoped or filtered page folds the same steps.
    pub covered: std::collections::BTreeSet<usize>,
    /// Completed steps counted since the boundary last moved.
    pub since: usize,
    /// How many times the boundary moved. Each move rewrites the head of the
    /// evidence, which is one cache break in the engine's prefix cache, so this
    /// is the number `bench` reports rather than a count kept twice.
    pub moves: usize,
    /// The task the run was inside when the boundary last had its chance to
    /// move. `None` at the top level.
    pub node: Option<usize>,
    /// Completed step ids in the order they were first seen.
    order: Vec<usize>,
    /// Every step id already counted, so repeated calls for the same finished
    /// step do not inflate the epoch count.
    seen: std::collections::BTreeSet<usize>,
}

impl Epoch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the boundary may move on this call.
    ///
    /// Inside a task it may not. Moving the window rewrites the head of the
    /// evidence, and a task's calls have to share one head or the engine
    /// re-reads a prefix it already cached - which on a CPU-bound model costs
    /// more than the tokens the window saves. Crossing into another task, or
    /// working at the top level where there is no task to protect, allows it.
    ///
    /// This is the scoping rule's last part: the epoch moves only at a node
    /// boundary.
    pub fn at_boundary(&mut self, node: Option<usize>) -> bool {
        match node {
            None => {
                self.node = None;
                true
            }
            Some(_) if self.node == node => false,
            Some(_) => {
                self.node = node;
                true
            }
        }
    }

    /// Count newly completed steps. Counting work is separate from permission
    /// to move the boundary: work done inside a task is remembered and counts
    /// when the next boundary is reached.
    pub fn observe(&mut self, completed: &[usize]) -> usize {
        let mut added = 0usize;
        for id in completed {
            if self.seen.insert(*id) {
                self.order.push(*id);
                added += 1;
            }
        }
        self.since += added;
        added
    }

    /// Move the masked band when the epoch has ended. Returns whether it moved,
    /// so the caller knows to rebuild the page it already built.
    ///
    /// A move that would not change the covered range is not counted: an
    /// unchanged snapshot must not be compacted again, and the first ten steps
    /// all fit inside the window so there is nothing to mask yet.
    pub fn advance(&mut self, page_chars: usize, budget: usize) -> bool {
        // Integer comparison on a threshold both sides compute the same way: a
        // page exactly at 60% is over, and float rounding must not decide that.
        let threshold = (budget as f32 * MASK_EPOCH_TOKEN_FRACTION) as usize;
        let full = budget > 0 && page_chars >= threshold;
        if self.since < MASK_WINDOW_TURNS && !full {
            return false;
        }
        let keep = MASK_WINDOW_TURNS.min(self.order.len());
        let cut = self.order.len() - keep;
        let next: std::collections::BTreeSet<usize> =
            self.order[..cut].iter().copied().collect();
        self.since = 0;
        if next == self.covered {
            return false;
        }
        self.covered = next;
        self.moves += 1;
        true
    }
}

/// The last thing a call reads: what the run is for, how far it has got, and
/// which attempt this is.
///
/// Built per call and never stored. A recitation kept in the history is a second
/// copy of a fact that has already moved on, and the copy is the one the model
/// would believe.
pub fn recitation(goal: &str, done: usize, total: usize, failed: usize, attempt: u32) -> String {
    let text = format!(
        "Before you answer - goal: {}\nProgress: {done} of {total} step(s) done, {failed} \
         failed. This is attempt {attempt}.",
        clip(goal.trim(), RECITATION_CHARS / 2)
    );
    clip(&text, RECITATION_CHARS)
}

/// Attach a captured artifact handle to an observation, so a clipped result
/// keeps a real way back to its bytes and a partial file read names the right
/// starting line.
fn attach_artifact(observation: &mut Observation, artifacts: &HashMap<usize, artifact::ArtifactRef>) {
    if observation.failed {
        return;
    }
    let Some(reference) = artifacts.get(&observation.step) else {
        return;
    };
    observation.artifact = Some(reference.handle.clone());
    observation.first_line = reference.first_line.max(1);
    if observation.source == Source::Other {
        observation.total_chars = reference.source_bytes.max(observation.digest.chars().count() as u64) as usize;
        observation.total_lines = observation.digest.lines().count().max(1);
    }
}

/// Build the observations a plan's finished steps produce.
pub fn observations(plan: &jynuu_protocol::Plan, before_index: usize, workspace: &std::path::Path) -> Vec<Observation> {
    observations_with_artifacts(plan, before_index, workspace, &HashMap::new())
}

/// `observations`, with the artifact handles captured for clipped results.
pub fn observations_with_artifacts(
    plan: &jynuu_protocol::Plan,
    before_index: usize,
    workspace: &std::path::Path,
    artifacts: &HashMap<usize, artifact::ArtifactRef>,
) -> Vec<Observation> {
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut out = Vec::new();
    for step in plan.steps.iter().take(before_index) {
        if step.status == StepStatus::Failed {
            let mut observation = Observation::failed(step);
            observation.task = task_of(plan, step.number);
            out.push(observation);
            continue;
        }
        if step.status != StepStatus::Done {
            continue;
        }
        let Some(result) = &step.result else {
            continue;
        };
        let trimmed = result.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Two steps returning the same text are shown once. Compare the whole
        // text, not a fixed prefix: two different results can share their first
        // 200 characters and both are evidence. The fingerprint is taken before
        // measuring so a duplicate never costs a file read.
        if !seen.insert(trimmed.to_string()) {
            continue;
        }
        let mut observation = Observation::done(step, workspace);
        observation.task = task_of(plan, step.number);
        attach_artifact(&mut observation, artifacts);
        out.push(observation);
    }
    out
}

/// The observations a call inside a task may see.
///
/// Three things survive the scope, and each is a rule rather than a preference:
///
/// * **The task's own results**, in full. They are what the step is working on.
/// * **A result the step names** (`STEP_<n>.result` into another task). The plan
///   declared that dependency, so hiding it would break a binding the plan
///   already relies on.
/// * **Every failure**, from any task. A failure is the stopping signal, and
///   masking one is how a run repeats a step it already lost.
///
/// Everything else from another task becomes that task's one digest line, at
/// the place its first step sits, so the page still reads in plan order.
pub fn observations_in_scope(
    plan: &jynuu_protocol::Plan,
    before_index: usize,
    workspace: &std::path::Path,
    scope: &Scope,
) -> Vec<Observation> {
    observations_in_scope_with_artifacts(plan, before_index, workspace, scope, &HashMap::new())
}

/// `observations_in_scope`, with artifact handles for clipped results.
pub fn observations_in_scope_with_artifacts(
    plan: &jynuu_protocol::Plan,
    before_index: usize,
    workspace: &std::path::Path,
    scope: &Scope,
    artifacts: &HashMap<usize, artifact::ArtifactRef>,
) -> Vec<Observation> {
    let Some(node) = scope.node else {
        // Not inside a task: nothing to narrow, and the page is what it was.
        return observations_with_artifacts(plan, before_index, workspace, artifacts);
    };
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut digested: Vec<usize> = Vec::new();
    let mut out = Vec::new();
    for step in plan.steps.iter().take(before_index) {
        if step.status == StepStatus::Failed {
            let mut observation = Observation::failed(step);
            observation.task = task_of(plan, step.number);
            out.push(observation);
            continue;
        }
        if step.status != StepStatus::Done {
            continue;
        }
        let Some(result) = &step.result else {
            continue;
        };
        let trimmed = result.trim();
        if trimmed.is_empty() {
            continue;
        }
        let root = plan.root_of(step.number);
        let own = root == Some(node);
        let named = scope.references.contains(&step.number);
        if !own && !named {
            if let Some(task) = root {
                if !digested.contains(&task) {
                    digested.push(task);
                    out.push(Observation::digest(task, crate::branch::digest(plan, task)));
                }
            }
            continue;
        }
        let fingerprint: String = trimmed.to_string();
        if !seen.insert(fingerprint) {
            continue;
        }
        let mut observation = Observation::done(step, workspace);
        observation.task = task_of(plan, step.number);
        attach_artifact(&mut observation, artifacts);
        out.push(observation);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(step: usize, target: &str, total_lines: usize, shown: usize) -> Observation {
        Observation {
            step,
            description: format!("step {step}"),
            tool: "read".into(),
            target: target.into(),
            source: Source::File,
            total_chars: total_lines * 40,
            total_lines,
            digest: (1..=shown).map(|n| format!("line {n}\n")).collect(),
            failed: false,
            task: None,
            is_digest: false,
            anchor: None,
            artifact: None,
            first_line: 1,
        }
    }

    /// A plan with two tasks, the first finished and the second about to run.
    fn two_tasks() -> jynuu_protocol::Plan {
        use jynuu_protocol::{NodeKind, PlanStep};
        let branch = |number: usize, goal: &str| PlanStep {
            number,
            description: goal.into(),
            kind: NodeKind::Branch,
            ..PlanStep::default()
        };
        let call = |number: usize, path: &str, parent: usize, result: Option<&str>| PlanStep {
            number,
            description: format!("write {path}"),
            tool: Some("write".into()),
            parameters: serde_json::json!({ "path": path }),
            status: if result.is_some() { StepStatus::Done } else { StepStatus::Pending },
            result: result.map(str::to_string),
            parent: Some(parent),
            depth: 1,
            ..PlanStep::default()
        };
        jynuu_protocol::Plan {
            goal: "two tasks".into(),
            steps: vec![
                branch(1, "task one"),
                call(2, "a.md", 1, Some("ALPHA RAW TEXT")),
                branch(3, "task two"),
                call(4, "b.md", 3, None),
            ],
            ..jynuu_protocol::Plan::default()
        }
    }

    /// The rule the phase exists for: a step inside task two is not handed task
    /// one's text. Four tasks sharing one context is only possible if the
    /// earlier three arrive as one line each.
    #[test]
    fn a_step_sees_its_own_task_and_not_another_tasks_text() {
        let plan = two_tasks();
        let scope = scope_of(&plan, 3);
        assert_eq!(scope.node, Some(3), "the step at index 3 serves task two");
        let page = render_page(
            &observations_in_scope(&plan, 3, std::path::Path::new("."), &scope),
            6_000,
        );
        assert!(!page.contains("ALPHA RAW TEXT"), "task one's text is gone: {page}");
        assert!(page.contains("task one"), "but its digest line is there: {page}");
    }

    /// A dependency the plan declared is not a stranger: hiding it would break
    /// a binding the plan already relies on.
    #[test]
    fn a_result_the_step_names_is_still_read() {
        let mut plan = two_tasks();
        plan.steps[3].parameters = serde_json::json!({
            "path": "b.md",
            "content": "STEP_2.result"
        });
        let scope = scope_of(&plan, 3);
        assert_eq!(scope.depends, vec![1], "the reference names a step of task one");
        assert_eq!(scope.references, vec![2], "and keeps the exact step it names");
        let page = render_page(
            &observations_in_scope(&plan, 3, std::path::Path::new("."), &scope),
            6_000,
        );
        assert!(page.contains("ALPHA RAW TEXT"), "the named result is read: {page}");
    }

    /// A failure is the stopping signal, and it does not belong to the task that
    /// owns it - a later task that cannot see one repeats the step it lost.
    #[test]
    fn a_failure_in_another_task_is_never_hidden() {
        let mut plan = two_tasks();
        plan.steps[1].status = StepStatus::Failed;
        plan.steps[1].error = Some("the file is locked".into());
        plan.steps[1].result = None;
        let scope = scope_of(&plan, 3);
        let page = render_page(
            &observations_in_scope(&plan, 3, std::path::Path::new("."), &scope),
            6_000,
        );
        assert!(page.contains("the file is locked"), "{page}");
    }

    /// The epoch moves only at a node boundary, so a whole task keeps one head
    /// of evidence and the engine's prefix cache survives it.
    #[test]
    fn the_epoch_does_not_move_inside_a_task() {
        let mut epoch = Epoch::new();
        assert!(epoch.at_boundary(Some(2)), "entering a task is a boundary");
        assert!(!epoch.at_boundary(Some(2)), "inside it the window stays put");
        assert!(epoch.at_boundary(Some(3)), "the next task is a boundary");
        assert!(epoch.at_boundary(None), "the top level has no task to protect");
        assert!(epoch.at_boundary(None));
    }

    /// A flat plan has no tasks, so nothing is narrowed and the window behaves
    /// exactly as it did.
    #[test]
    fn a_flat_plan_is_not_scoped() {
        let plan = jynuu_protocol::Plan {
            goal: "one job".into(),
            steps: vec![jynuu_protocol::PlanStep {
                number: 1,
                description: "read".into(),
                tool: Some("read".into()),
                parameters: serde_json::json!({ "path": "a.md" }),
                status: StepStatus::Done,
                result: Some("ALPHA RAW TEXT".into()),
                ..jynuu_protocol::PlanStep::default()
            }],
            ..jynuu_protocol::Plan::default()
        };
        assert_eq!(scope_of(&plan, 0).node, None);
        let page = render_page(
            &observations_in_scope(&plan, 1, std::path::Path::new("."), &scope_of(&plan, 0)),
            6_000,
        );
        assert!(page.contains("ALPHA RAW TEXT"), "{page}");
    }

    #[test]
    fn the_newest_step_survives_a_tight_budget() {
        let page = render_page(
            &[
                file(1, "old.txt", 100, 60),
                file(2, "mid.txt", 100, 60),
                file(3, "new.txt", 100, 60),
            ],
            1_200,
        );
        assert!(
            page.contains("Step 3"),
            "the step that just ran is the one the answer is about: {page}"
        );
        assert!(!page.contains("Step 1:"), "the oldest block gives way first: {page}");
    }

    #[test]
    fn a_clipped_file_leaves_a_continuation_pointer() {
        let page = render_page(&[file(1, "notes/a.txt", 240, 40)], 6_000);
        assert!(page.contains("240 lines"), "{page}");
        assert!(
            page.contains("offset=41"),
            "the page must name the line that was not shown: {page}"
        );
    }

    /// A preview that starts at line 121 points at line 141 after 20 whole
    /// lines, and a captured artifact handle gives a byte-addressed way back.
    #[test]
    fn context_artifact_pointer_carries_handle_and_first_line() {
        let mut observation = file(1, "notes/a.txt", 160, 20);
        observation.first_line = 121;
        observation.digest = (121..=140).map(|n| format!("line {n}\n")).collect();
        observation.artifact = Some("ev-test".into());
        let page = render_page(&[observation], 6_000);
        assert!(page.contains("offset=141"), "{page}");
        assert!(page.contains("artifact handle \"ev-test\""), "{page}");
        assert!(page.contains("showing from line 121"), "{page}");
    }

    #[test]
    fn a_command_result_is_not_offered_as_re_readable() {
        let page = render_page(
            &[Observation {
                step: 1,
                description: "run it".into(),
                tool: "shell".into(),
                target: "shell".into(),
                source: Source::Other,
                total_chars: 9_000,
                total_lines: 200,
                digest: "output\n".into(),
                failed: false,
                task: None,
                is_digest: false,
                anchor: None,
                artifact: None,
                first_line: 1,
            }],
            6_000,
        );
        assert!(
            !page.contains("read("),
            "a command result has no line address to resume at: {page}"
        );
        assert!(page.contains("not a file"), "{page}");
    }

    #[test]
    fn every_file_is_indexed_even_when_spilled() {
        let page = render_page(
            &[
                file(1, "first.txt", 50, 20),
                file(2, "second.txt", 50, 20),
                file(3, "third.txt", 50, 20),
            ],
            900,
        );
        for name in ["first.txt", "second.txt", "third.txt"] {
            assert!(page.contains(name), "{name} must stay reachable: {page}");
        }
    }

    #[test]
    fn an_empty_plan_renders_nothing() {
        assert!(render_page(&[], 6_000).is_empty());
    }

    /// A failure is the stopping signal: under a tight page it is rendered
    /// before a newer successful log, never traded for it.
    #[test]
    fn an_older_failure_beats_a_newer_successful_log() {
        let observations = vec![
            failed(2, "shell", "cargo test", "test failed: expected 4 got 5"),
            file(9, "newest.txt", 40, 30),
        ];
        let page = render_page(&observations, 420);
        assert!(
            page.contains("expected 4 got 5"),
            "the failure reason survives a tight page: {page}"
        );
    }

    /// Duplicate detection compares the whole result, not a fixed prefix: two
    /// results sharing their first 200 characters are still two facts.
    #[test]
    fn results_with_the_same_prefix_but_different_endings_both_survive() {
        let prefix = "x".repeat(200);
        let step = |number: usize, result: String| jynuu_protocol::PlanStep {
            number,
            description: format!("run {number}"),
            tool: Some("shell".into()),
            parameters: serde_json::json!({}),
            status: StepStatus::Done,
            result: Some(result),
            ..jynuu_protocol::PlanStep::default()
        };
        let plan = jynuu_protocol::Plan {
            goal: "two logs".into(),
            steps: vec![
                step(1, format!("{prefix} END-A")),
                step(2, format!("{prefix} END-B")),
            ],
            ..jynuu_protocol::Plan::default()
        };
        let observations = observations(&plan, 2, std::path::Path::new("."));
        assert_eq!(observations.len(), 2, "different endings are not duplicates");
        let page = render_page(&observations, 6_000);
        assert!(page.contains("END-A") && page.contains("END-B"), "{page}");
    }

    #[test]
    fn a_failure_is_never_spilled_to_a_bare_count() {
        let page = render_page(
            &[Observation {
                step: 4,
                description: "write it".into(),
                tool: "write".into(),
                target: "write".into(),
                source: Source::Other,
                total_chars: 0,
                total_lines: 0,
                digest: "FAILED: write requires content".into(),
                failed: true,
                task: None,
                is_digest: false,
                anchor: None,
                artifact: None,
                first_line: 1,
            }],
            6_000,
        );
        assert!(page.contains("FAILED"), "{page}");
        assert!(page.contains("requires content"), "{page}");
    }

    fn failed(step: usize, tool: &str, target: &str, reason: &str) -> Observation {
        Observation {
            step,
            description: format!("step {step}"),
            tool: tool.into(),
            target: target.into(),
            source: Source::Other,
            total_chars: 0,
            total_lines: 0,
            digest: format!("FAILED: {reason}"),
            failed: true,
            task: None,
            is_digest: false,
            anchor: None,
            artifact: None,
            first_line: 1,
        }
    }

    /// The rule masking must never break: a failure is the stopping signal, and
    /// a run that cannot see one repeats the step it already failed at.
    #[test]
    fn a_failure_survives_compaction() {
        let mut observations: Vec<Observation> =
            (1..=12).map(|n| file(n, &format!("f{n}.txt"), 20, 5)).collect();
        observations.insert(2, failed(3, "append_line", "docs/b.md", "docs/b.md is not a file"));

        let page = mask(&observations, 8, 6_000);
        assert!(
            page.contains("append_line(docs/b.md) -> FAILED: docs/b.md is not a file"),
            "the failure is listed in full, not counted: {page}"
        );
    }

    /// A placeholder has to keep enough to act on: the tool, the argument it was
    /// given, and what happened. A count of steps is not a memory.
    #[test]
    fn a_placeholder_keeps_the_tool_name_argument_and_status() {
        let older = vec![
            file(1, "a.txt", 20, 5),
            failed(2, "append_line", "b.md", "b.md is a directory"),
        ];
        let page = mask(&older, older.len(), 6_000);
        assert!(page.contains("read x1"), "{page}");
        assert!(page.contains("append_line x1"), "{page}");
        assert!(
            page.contains("append_line(b.md) -> FAILED: b.md is a directory"),
            "{page}"
        );
    }

    /// The boundary is the cache prefix. Two calls inside one epoch must share
    /// the head of the page, or every call re-reads what it already had.
    #[test]
    fn the_prefix_is_stable_within_an_epoch() {
        let twelve: Vec<Observation> =
            (1..=12).map(|n| file(n, &format!("f{n}.txt"), 20, 5)).collect();
        let thirteen: Vec<Observation> =
            (1..=13).map(|n| file(n, &format!("f{n}.txt"), 20, 5)).collect();

        let first = mask(&twelve, 4, 6_000);
        let second = mask(&thirteen, 4, 6_000);
        let fold = fold_line(&twelve[..4]);
        let head: String = first.chars().take(fold.chars().count()).collect();
        let other: String = second.chars().take(fold.chars().count()).collect();
        assert_eq!(head, other, "the masked head is the same text in both calls");
        assert!(second.len() > first.len(), "the window grew, the head did not");
    }

    /// The window moves once per epoch, not once per step - and an epoch ends at
    /// ten steps or at 60% of the budget, whichever comes first.
    #[test]
    fn masking_happens_once_per_epoch_not_once_per_turn() {
        let mut epoch = Epoch::new();
        for step in 1..MASK_WINDOW_TURNS {
            assert_eq!(epoch.observe(&[step]), 1, "step {step} is new work");
            assert!(!epoch.advance(100, 6_000), "the window moved at step {step}");
        }
        assert_eq!(epoch.observe(&[MASK_WINDOW_TURNS]), 1);
        assert!(
            !epoch.advance(100, 6_000),
            "ten observations all fit inside the window, so there is no band to mask"
        );
        assert!(epoch.covered.is_empty());

        for step in 11..20 {
            assert_eq!(epoch.observe(&[step]), 1);
            assert!(!epoch.advance(100, 6_000), "a second move at step {step}");
        }
        assert_eq!(epoch.observe(&[20]), 1);
        assert!(epoch.advance(100, 6_000));
        assert_eq!(
            epoch.covered,
            (1..=10).collect(),
            "the boundary moved once, by one epoch"
        );
        assert_eq!(epoch.moves, 1);
        assert!(
            !epoch.advance(6_000, 6_000),
            "an unchanged snapshot is not compacted again"
        );

        // Repeated calls for the same finished step do not count again.
        let before = epoch.since;
        assert_eq!(epoch.observe(&[20]), 0, "an already-seen step is not new work");
        assert_eq!(epoch.since, before);

        let mut early = Epoch::new();
        epoch_observe_range(&mut early, 1, 12);
        assert!(
            early.advance((6_000.0 * MASK_EPOCH_TOKEN_FRACTION) as usize, 6_000),
            "a page at 60% of the budget ends the epoch early"
        );
    }

    fn epoch_observe_range(epoch: &mut Epoch, start: usize, end: usize) {
        let steps: Vec<usize> = (start..=end).collect();
        epoch.observe(&steps);
    }

    /// The masked band is selected by stable step numbers, so the same epoch
    /// folds the same steps even when a scoped call's observation list is
    /// filtered to a different set of positions.
    #[test]
    fn the_masked_band_is_tracked_by_step_id_not_vector_index() {
        let mut epoch = Epoch::new();
        let all: Vec<usize> = (1..=20).collect();
        epoch.observe(&all);
        assert!(epoch.advance(100, 6_000));
        assert_eq!(epoch.covered, (1..=10).collect());
        let even: Vec<Observation> = (1..=20)
            .filter(|n| n % 2 == 0)
            .map(|n| file(n, &format!("f{n}.txt"), 20, 5))
            .collect();
        let page = mask_covered(&even, &epoch.covered);
        assert!(
            page.contains("earlier step(s) masked"),
            "the band folds by step id even in a filtered list: {page}"
        );
        assert!(page.contains("Step 20"), "the window still shows newer steps: {page}");
    }

    /// A dependency keeps the exact step it names; unrelated raw results of
    /// the same task stay behind its digest line.
    #[test]
    fn a_dependency_keeps_only_the_step_it_names() {
        use jynuu_protocol::{NodeKind, PlanStep};
        let branch = |number: usize, goal: &str| PlanStep {
            number,
            description: goal.into(),
            kind: NodeKind::Branch,
            ..PlanStep::default()
        };
        let call = |number: usize, path: &str, parent: usize, result: Option<&str>| PlanStep {
            number,
            description: format!("write {path}"),
            tool: Some("write".into()),
            parameters: serde_json::json!({ "path": path }),
            status: if result.is_some() { StepStatus::Done } else { StepStatus::Pending },
            result: result.map(str::to_string),
            parent: Some(parent),
            depth: 1,
            ..PlanStep::default()
        };
        let mut plan = jynuu_protocol::Plan {
            goal: "two tasks".into(),
            steps: vec![
                branch(1, "task one"),
                call(2, "a.md", 1, Some("STEP TWO RAW")),
                call(5, "a2.md", 1, Some("STEP FIVE RAW")),
                branch(3, "task two"),
                call(4, "b.md", 3, None),
            ],
            ..jynuu_protocol::Plan::default()
        };
        plan.steps[4].parameters = serde_json::json!({
            "path": "b.md",
            "content": "STEP_2.result"
        });
        let scope = scope_of(&plan, 4);
        assert_eq!(scope.depends, vec![1]);
        assert_eq!(scope.references, vec![2], "only the named step is referenced");
        let page = render_page(
            &observations_in_scope(&plan, 5, std::path::Path::new("."), &scope),
            6_000,
        );
        assert!(page.contains("STEP TWO RAW"), "the named step stays raw: {page}");
        assert!(
            !page.contains("STEP FIVE RAW"),
            "an unrelated result of the depended task is not shown raw: {page}"
        );
        assert!(page.contains("task one"), "its digest line still names the task: {page}");
    }

    /// The measurement the phase exists for: on a long plan the page the answer
    /// reads is smaller with the window than without it - 2,189 chars against
    /// 5,970 for a 101-step plan - because the masked band is one line instead
    /// of ninety stubs, and the ten blocks inside the window are the ones with
    /// content.
    #[test]
    fn a_long_plan_costs_less_with_the_window() {
        let observations: Vec<Observation> = (1..=101)
            .map(|n| file(n, &format!("doc{n:02}.md"), 40, 8))
            .collect();
        let whole = render_page(&observations, 6_000).chars().count();
        let windowed = mask(&observations, 91, 6_000).chars().count();
        assert!(windowed < whole, "windowed {windowed} vs whole {whole}");
        assert!(
            windowed * 2 < whole,
            "the window should roughly halve the page: {windowed} vs {whole}"
        );
    }

    /// The recitation says what the run is for and how far it has got, and it is
    /// capped: it is repeated on every call.
    #[test]
    fn the_recitation_names_the_goal_and_the_progress() {
        let text = recitation("append reviewed to every doc", 12, 24, 1, 2);
        assert!(text.contains("append reviewed to every doc"), "{text}");
        assert!(text.contains("12 of 24"), "{text}");
        assert!(text.contains("1 failed"), "{text}");
        assert!(text.contains("attempt 2"), "{text}");
        assert!(text.chars().count() <= RECITATION_CHARS, "{}", text.chars().count());

        let long = recitation(&"x".repeat(2_000), 0, 1, 0, 1);
        assert!(long.chars().count() <= RECITATION_CHARS);
    }
}
