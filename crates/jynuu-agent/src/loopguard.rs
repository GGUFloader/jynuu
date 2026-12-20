//! Refusing a loop before it reaches the environment.
//!
//! A small model under a long job repeats itself. Three shapes recur, and each
//! has a different cost, so each gets its own counter rather than one "stuck"
//! flag:
//!
//! - **The same call failing the same way.** The tool is asked again with the
//!   arguments it already rejected. After `LOOP_ADVISE_AT` the turn says so;
//!   after `LOOP_REFUSE_AT` the call is refused *before* it runs, which is the
//!   point - the environment has already answered this question three times,
//!   and the fourth ask costs the same as the first three. The bound and
//!   `RETRIES_PER_JOB` are the same three seen from both sides: the job spends
//!   its attempts, and a later step repeating that exact call spends nothing.
//! - **Looking without deciding.** Five reads in a row with no write, no
//!   command and no answer. Nothing is wrong with any one of them; the run has
//!   simply stopped making progress, and one nudge ("you have read enough to
//!   act") is cheaper than a sixth read.
//! - **A round that produced nothing.** A re-plan that adds a step which does
//!   not move anything from `Pending` to `Done` is a round that bought nothing.
//!   `STALL_ROUNDS` of those ends the run with a report rather than another
//!   round.
//!
//! The guard is advisory by construction: it holds counters and returns
//! verdicts. It never touches a tool, a plan or a file, so a bug here costs a
//! nudge and not a turn.

use jynuu_core::config::{
    LOOK_ONLY_STREAK, LOOP_ADVISE_AT, LOOP_REFUSE_AT, REPEAT_ADVISE_AT, REPEAT_REFUSE_AT,
    STALL_ROUNDS,
};
use serde_json::Value;
use std::collections::HashSet;

/// What the guard says about the next call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Nothing to say. The call runs.
    Allow,
    /// The call may run, and the turn should tell the reader why it is a
    /// repeat. Emitted once per signature, not once per attempt.
    Advise(String),
    /// The call does not run. The environment has answered it enough times.
    Refuse(String),
}

/// The tools that only look. A run of these with no write is a run that has
/// stopped deciding.
const LOOK_TOOLS: &[&str] = &[
    "read",
    "list_directory",
    "grep",
    "glob",
    "find_in_document",
    "find_file",
    "open_document",
    "list_backups",
];

/// Whether a tool only observes. Public because the guard's rule is the
/// tool's category, and a test should be able to ask without building a guard.
pub fn looks_only(tool: &str) -> bool {
    LOOK_TOOLS.contains(&tool)
}

/// Whether a call only observes, including a `shell` line that only
/// reads (`cat`, `findstr`, `git diff`). The command line must be inspected,
/// because the same tool can also write.
pub fn is_look(tool: Option<&str>, params: Option<&Value>) -> bool {
    let Some(tool) = tool else {
        return false;
    };
    if looks_only(tool) {
        return true;
    }
    if tool == "shell" {
        return params
            .and_then(|params| params.get("command"))
            .and_then(Value::as_str)
            .map(crate::tools::shell::reads_only)
            .unwrap_or(false);
    }
    false
}

#[derive(Debug, Default)]
pub struct LoopGuard {
    /// Signatures the reader has already been told about.
    advised: HashSet<String>,
    /// Consecutive look-only steps that succeeded.
    looking: usize,
    /// Whether the look-only nudge has been spent this turn.
    nudged: bool,
    /// Re-plan rounds that produced no newly finished step.
    stalled: u32,
    /// The last successful non-look call and how many times in a row it has
    /// succeeded with no other successful call in between.
    repeat: Option<(String, u32)>,
    /// Signatures the reader has already been told are repeating.
    repeat_advised: HashSet<String>,
    /// The reason the last review gave for a no-move round.
    last_reason: Option<String>,
}

impl LoopGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// The verdict for a call about to run. `attempts` is the count the
    /// orchestrator holds for this exact call, before this attempt - the guard
    /// does not keep a second copy of it, because two counts of one fact is how
    /// a bound and a report start to disagree.
    pub fn before_call(&mut self, signature: &str, attempts: u32) -> Verdict {
        if attempts >= LOOP_REFUSE_AT {
            return Verdict::Refuse(format!(
                "this call already failed {attempts} times, so it is not being run again"
            ));
        }
        if attempts >= LOOP_ADVISE_AT && self.advised.insert(signature.to_string()) {
            return Verdict::Advise(format!(
                "this call has already failed {attempts} times; running it once more"
            ));
        }
        Verdict::Allow
    }

    /// Record a finished step. `succeeded` is the environment's answer, not the
    /// tool's own report. What the guard keeps is the *shape* of the run - a
    /// streak of looks with nothing decided after them - because how often one
    /// call failed is already the orchestrator's count.
    pub fn after_step(&mut self, tool: Option<&str>, succeeded: bool) {
        self.after_step_call(tool, None, succeeded);
    }

    fn after_step_call(&mut self, tool: Option<&str>, params: Option<&Value>, succeeded: bool) {
        let Some(tool) = tool else {
            return;
        };
        if is_look(Some(tool), params) && succeeded {
            self.looking += 1;
        } else {
            // A write, a command or a failure ends the run of looking: the run
            // is doing something, or it has a reason to report.
            self.looking = 0;
            if succeeded {
                // A real change resets a progress stall: only a run with no
                // state change keeps the reviewer's verdict alive.
                self.stalled = 0;
                self.last_reason = None;
            }
        }
    }

    /// Record a finished call, including the signature of the call.
    ///
    /// A successful call that is not a look is tracked as a possible repeat:
    /// the same signature succeeding again with no other successful call in
    /// between is a cycle, not progress. Look-only tools stay with the look
    /// streak, and a failed call leaves the repeat count alone - how often one
    /// call failed is already the orchestrator's count.
    pub fn after_call(
        &mut self,
        tool: Option<&str>,
        params: Option<&Value>,
        signature: &str,
        succeeded: bool,
    ) {
        self.after_step_call(tool, params, succeeded);
        let Some(tool) = tool else {
            return;
        };
        if !succeeded || is_look(Some(tool), params) || signature.is_empty() {
            return;
        }
        match &mut self.repeat {
            Some((previous, count)) if previous == signature => *count += 1,
            _ => self.repeat = Some((signature.to_string(), 1)),
        }
    }

    /// The verdict for a call about to run when the same successful call has
    /// already run with no state change in between.
    ///
    /// Two prior successes earn one sentence; three prior successes refuse the
    /// call before it runs. A refused repeat changed nothing, so the count is
    /// not reset and every further identical call is refused until a different
    /// call succeeds.
    pub fn repeat_verdict(&mut self, signature: &str) -> Verdict {
        let Some((previous, count)) = &self.repeat else {
            return Verdict::Allow;
        };
        if previous != signature || *count < REPEAT_ADVISE_AT {
            return Verdict::Allow;
        }
        if *count >= REPEAT_REFUSE_AT {
            return Verdict::Refuse(format!(
                "the same call has already succeeded {count} times with nothing changed in \
                 between; it is not being run again - act on the result or answer"
            ));
        }
        if self.repeat_advised.insert(signature.to_string()) {
            return Verdict::Advise(format!(
                "this exact call has already succeeded {count} times with nothing changed in \
                 between; running it once more"
            ));
        }
        Verdict::Allow
    }

    /// The nudge for a run of looks, once. `None` afterwards, so the reader is
    /// not told the same thing on every step.
    pub fn look_only_nudge(&mut self) -> Option<String> {
        if self.nudged || self.looking < LOOK_ONLY_STREAK {
            return None;
        }
        self.nudged = true;
        Some(format!(
            "{n} steps in a row only looked at the workspace. Act on what you have, or say what \
             is still missing.",
            n = self.looking
        ))
    }

    /// The refusal for a look-only call once the run has stopped deciding.
    ///
    /// The nudge is one line; this is the bound behind it. Five reads is a
    /// plausible plan, the sixth is a run that has stopped deciding, so the
    /// read is refused before it runs and the model is told which three moves
    /// remain: write, command, or answer. The streak is not reset by a refusal
    /// (a refused call changed nothing), so every further read is refused
    /// until a write, a command or an answer ends the streak.
    pub fn look_only_refusal(&self, tool: &str, params: Option<&Value>) -> Option<String> {
        if self.looking >= LOOK_ONLY_STREAK && is_look(Some(tool), params) {
            return Some(format!(
                "{n} steps in a row only looked at the workspace, so this look is refused \
                 before it runs. Act on what you already have: write or edit a file, run a \
                 command that changes something or run the tests, or answer with what you \
                 know.",
                n = self.looking
            ));
        }
        None
    }

    /// Record a re-plan round. `moved` is whether any step reached `Done` in
    /// that round.
    pub fn after_round(&mut self, moved: bool) -> Verdict {
        if moved {
            self.stalled = 0;
            self.last_reason = None;
            return Verdict::Allow;
        }
        self.stalled += 1;
        if self.stalled >= STALL_ROUNDS {
            return Verdict::Refuse(format!(
                "the last {} re-plan rounds added no finished step, so the run is stopping here",
                self.stalled
            ));
        }
        Verdict::Allow
    }

    pub fn stalled_rounds(&self) -> u32 {
        self.stalled
    }

    /// Record a re-plan round with the progress reviewer's verdict.
    ///
    /// A round stalls when the reviewer says it made no progress, or when its
    /// reason is the same as the last stalled round's - OpenCode's
    /// `sameReason(previous, reason) || !progress`. Any other round resets the
    /// stall and forgets the old reason.
    pub fn after_review(&mut self, progress: bool, reason: &str) -> Verdict {
        let repeated = self
            .last_reason
            .as_deref()
            .map(|previous| crate::progress::same_reason(previous, reason))
            .unwrap_or(false);
        // The reason is kept even when the round counted as progress: the next
        // review is compared against this one, as OpenCode's judge compares
        // against the last verdict's reason.
        self.last_reason = Some(reason.to_string());
        if progress && !repeated {
            self.stalled = 0;
            return Verdict::Allow;
        }
        self.stalled += 1;
        if self.stalled >= STALL_ROUNDS {
            return Verdict::Refuse(format!("not making progress: {reason}"));
        }
        Verdict::Allow
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A count of two failures is worth a sentence; a count of three is a call
    /// that does not run - and the refusal happens *before* the call, which is
    /// the only place it can stop the environment being asked a fourth time.
    #[test]
    fn advice_comes_at_two_failures_and_a_refusal_at_three() {
        let mut guard = LoopGuard::new();
        let signature = "read:{path=\"missing.txt\"}";

        assert_eq!(guard.before_call(signature, 0), Verdict::Allow);
        assert!(matches!(guard.before_call(signature, 1), Verdict::Allow));
        match guard.before_call(signature, LOOP_ADVISE_AT) {
            Verdict::Advise(text) => assert!(text.contains("already failed 2 times"), "{text}"),
            other => panic!("expected advice, got {other:?}"),
        }
        match guard.before_call(signature, LOOP_REFUSE_AT) {
            Verdict::Refuse(text) => assert!(text.contains("not being run again"), "{text}"),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// Advice is given once. A reader told on every attempt is a reader who
    /// stops reading.
    #[test]
    fn advice_is_given_once_per_call() {
        let mut guard = LoopGuard::new();
        let signature = "read:{path=\"missing.txt\"}";
        assert!(matches!(guard.before_call(signature, 2), Verdict::Advise(_)));
        assert_eq!(guard.before_call(signature, 2), Verdict::Allow);
    }

    /// The guard judges the count it is handed, not a copy of its own. The
    /// orchestrator owns how often a call failed, and a second count here would
    /// be a bound that drifts from the report it produces.
    #[test]
    fn the_failure_count_is_the_callers_not_the_guards() {
        let mut guard = LoopGuard::new();
        let signature = "write:{path=\"a.txt\"}";
        guard.after_step(Some("write"), false);
        guard.after_step(Some("write"), false);
        assert_eq!(
            guard.before_call(signature, 0),
            Verdict::Allow,
            "the guard keeps no count of its own"
        );
        assert!(matches!(guard.before_call(signature, 2), Verdict::Advise(_)));
    }

    /// Five looks and no decision: one nudge, and only one.
    #[test]
    fn a_run_of_reads_with_no_decision_gets_one_nudge() {
        let mut guard = LoopGuard::new();
        for index in 0..LOOK_ONLY_STREAK {
            guard.after_step(Some("read"), true);
            if index + 1 < LOOK_ONLY_STREAK {
                assert!(guard.look_only_nudge().is_none(), "too early at {}", index + 1);
            }
        }
        let nudge = guard.look_only_nudge().expect("five looks is a stall");
        assert!(nudge.contains("only looked"), "{nudge}");
        assert!(guard.look_only_nudge().is_none(), "one nudge, not one per step");
    }

    /// A write ends the run of looking, and a failed read is not progress to
    /// nudge about - it is a failure to report.
    #[test]
    fn a_write_or_a_failure_ends_the_run_of_looking() {
        let mut guard = LoopGuard::new();
        for _ in 0..LOOK_ONLY_STREAK - 1 {
            guard.after_step(Some("read"), true);
        }
        guard.after_step(Some("write"), true);
        for _ in 0..LOOK_ONLY_STREAK - 1 {
            guard.after_step(Some("read"), true);
        }
        assert!(guard.look_only_nudge().is_none(), "the write reset the streak");

        let mut guard = LoopGuard::new();
        for _ in 0..LOOK_ONLY_STREAK {
            guard.after_step(Some("read"), false);
        }
        assert!(guard.look_only_nudge().is_none(), "failures are not a stall of this kind");
    }

    /// The sixth look is refused before it runs, and the refusal does not reset
    /// the streak: a refused call changed nothing, so the next read is refused
    /// too until something acts.
    #[test]
    fn after_five_looks_another_read_only_call_is_refused_before_it_runs() {
        let mut guard = LoopGuard::new();
        for _ in 0..LOOK_ONLY_STREAK {
            assert!(guard.look_only_refusal("read", None).is_none());
            guard.after_step(Some("read"), true);
        }
        let refusal = guard
            .look_only_refusal("read", None)
            .expect("the sixth look is refused");
        assert!(refusal.contains("refused before it runs"), "{refusal}");
        assert!(
            guard.look_only_refusal("shell", None).is_none(),
            "a command is the way out of the streak"
        );
        assert!(guard.look_only_refusal("write", None).is_none());
        guard.after_step(Some("shell"), true);
        assert!(
            guard.look_only_refusal("read", None).is_none(),
            "a command ends the run of looking"
        );
    }

    /// A read-only shell line is a look: five of them earn the same nudge and
    /// the sixth is refused before it runs, while a mutating command still
    /// ends the streak and is never refused by this rule.
    #[test]
    fn a_shell_read_counts_as_a_look_and_can_be_refused() {
        let mut guard = LoopGuard::new();
        let read = json!({"command": "cat tests.py"});
        let signature = "shell:{\"command\":\"cat tests.py\"}";
        for _ in 0..LOOK_ONLY_STREAK {
            assert!(guard.look_only_refusal("shell", Some(&read)).is_none());
            guard.after_call(Some("shell"), Some(&read), signature, true);
        }
        assert!(guard.look_only_nudge().is_some(), "five shell reads are a look streak");
        assert!(
            guard.look_only_refusal("shell", Some(&read)).is_some(),
            "the sixth shell read is refused"
        );
        assert_eq!(
            guard.repeat_verdict(signature),
            Verdict::Allow,
            "a shell read stays with the look streak, not the repeat counter"
        );
        let write = json!({"command": "cargo test"});
        assert!(
            guard.look_only_refusal("shell", Some(&write)).is_none(),
            "a real command is the way out"
        );
        guard.after_call(Some("shell"), Some(&write), "shell:{\"command\":\"cargo test\"}", true);
        assert!(
            guard.look_only_refusal("shell", Some(&read)).is_none(),
            "the mutating command ended the look streak"
        );
    }

    /// A round that finishes nothing is a round that bought nothing. Two of
    /// them end the run instead of buying a third.
    #[test]
    fn a_stalled_run_stops_after_the_bound() {
        let mut guard = LoopGuard::new();
        assert_eq!(guard.after_round(false), Verdict::Allow);
        match guard.after_round(false) {
            Verdict::Refuse(text) => assert!(text.contains("stopping here"), "{text}"),
            other => panic!("expected a refusal, got {other:?}"),
        }
        assert_eq!(guard.stalled_rounds(), STALL_ROUNDS);
    }

    /// A round that finishes a step resets the stall: a slow run is not a
    /// stalled one.
    #[test]
    fn a_round_that_finishes_a_step_resets_the_stall() {
        let mut guard = LoopGuard::new();
        guard.after_round(false);
        guard.after_round(true);
        assert_eq!(guard.stalled_rounds(), 0);
        assert_eq!(guard.after_round(false), Verdict::Allow, "one stall is not two");
    }

    /// The same reason twice is a stall even when the reviewer claims
    /// progress: repeating the same judgement is the cycle, not the verdict.
    #[test]
    fn the_same_reason_twice_is_a_stall_even_when_progress_is_claimed() {
        let mut guard = LoopGuard::new();
        assert_eq!(guard.after_review(true, "same failure again"), Verdict::Allow);
        assert_eq!(
            guard.after_review(true, "  Same   failure AGAIN "),
            Verdict::Allow,
            "one repeated reason is one stall, not two"
        );
        match guard.after_review(true, "same failure again") {
            Verdict::Refuse(text) => {
                assert!(text.starts_with("not making progress:"), "{text}");
                assert!(text.contains("same failure again"), "{text}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
        assert_eq!(guard.stalled_rounds(), STALL_ROUNDS);
    }

    /// A different reason with progress resets the stall: two slow rounds are
    /// not a loop when the reviewer names two different advances.
    #[test]
    fn a_progress_review_resets_the_stall() {
        let mut guard = LoopGuard::new();
        guard.after_review(false, "read the same file again");
        assert_eq!(guard.after_review(true, "found the failing test"), Verdict::Allow);
        assert_eq!(guard.stalled_rounds(), 0);
        assert_eq!(
            guard.after_review(false, "read the same file again"),
            Verdict::Allow,
            "the earlier reason was forgotten with the reset"
        );
    }

    /// Two stalled reviews end the run with the reviewer's reason in the
    /// refusal, so the report says why rather than only that it stopped.
    #[test]
    fn two_stalls_end_with_the_reason_in_the_message() {
        let mut guard = LoopGuard::new();
        assert_eq!(guard.after_review(false, "ran the same command again"), Verdict::Allow);
        match guard.after_review(false, "no edit was made") {
            Verdict::Refuse(text) => {
                assert!(text.contains("not making progress: no edit was made"), "{text}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// The same successful call is a repeat, not a retry: the third ask runs
    /// with one sentence, the fourth is refused before it runs.
    #[test]
    fn the_same_successful_call_is_advised_then_refused() {
        let mut guard = LoopGuard::new();
        let signature = "shell:{\"command\":\"cargo test\"}";
        guard.after_call(Some("shell"), None, signature, true);
        assert_eq!(guard.repeat_verdict(signature), Verdict::Allow);
        guard.after_call(Some("shell"), None, signature, true);
        match guard.repeat_verdict(signature) {
            Verdict::Advise(note) => assert!(note.contains("already succeeded 2 times"), "{note}"),
            other => panic!("expected advice, got {other:?}"),
        }
        guard.after_call(Some("shell"), None, signature, true);
        match guard.repeat_verdict(signature) {
            Verdict::Refuse(text) => {
                assert!(text.contains("already succeeded 3 times"), "{text}");
                assert!(text.contains("not being run again"), "{text}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// A different successful call in between resets the repeat. A failure
    /// changed nothing in the workspace, so it leaves the repeat alone.
    #[test]
    fn a_different_successful_call_clears_the_repeat_and_a_failure_does_not() {
        let mut guard = LoopGuard::new();
        let first = "shell:{\"command\":\"cargo test\"}";
        guard.after_call(Some("shell"), None, first, true);
        guard.after_call(Some("shell"), None, first, true);
        guard.after_call(Some("write"), None, "write:{\"path\":\"a.txt\"}", true);
        assert_eq!(
            guard.repeat_verdict(first),
            Verdict::Allow,
            "the write changed the state, so the command is not a repeat"
        );

        let mut guard = LoopGuard::new();
        guard.after_call(Some("shell"), None, first, true);
        guard.after_call(Some("shell"), None, first, true);
        guard.after_call(Some("read"), None, "read:{\"path\":\"missing.txt\"}", false);
        match guard.repeat_verdict(first) {
            Verdict::Advise(_) => {}
            other => panic!("a failure does not clear the repeat, got {other:?}"),
        }
    }

    /// Writing the same bytes twice is not progress either: the same write
    /// signature counts as a repeat.
    #[test]
    fn the_same_write_twice_is_a_repeat() {
        let mut guard = LoopGuard::new();
        let signature = "write:{\"path\":\"a.txt\",\"content\":\"same\"}";
        guard.after_call(Some("write"), None, signature, true);
        guard.after_call(Some("write"), None, signature, true);
        assert!(matches!(guard.repeat_verdict(signature), Verdict::Advise(_)));
    }

    /// Look-only tools stay with the look streak and the read ledger; the
    /// repeat counter would fire long before the sixth read.
    #[test]
    fn look_tools_are_not_tracked_as_repeats() {
        let mut guard = LoopGuard::new();
        let signature = "read:{\"path\":\"a.txt\"}";
        for _ in 0..5 {
            guard.after_call(Some("read"), None, signature, true);
        }
        assert_eq!(guard.repeat_verdict(signature), Verdict::Allow);
    }

    /// One sentence per signature, not one per call.
    #[test]
    fn a_repeat_advice_is_given_once_per_signature() {
        let mut guard = LoopGuard::new();
        let signature = "shell:{\"command\":\"dir\"}";
        guard.after_call(Some("shell"), None, signature, true);
        guard.after_call(Some("shell"), None, signature, true);
        assert!(matches!(guard.repeat_verdict(signature), Verdict::Advise(_)));
        assert_eq!(guard.repeat_verdict(signature), Verdict::Allow);
    }

    /// The look-only rule is a list of tools, and it has to match the registry:
    /// a tool added as an observation and forgotten here would never trigger the
    /// nudge. `Document` counts as observation - opening a document and finding
    /// a passage in it write nothing.
    #[test]
    fn every_look_tool_is_a_reading_tool() {
        let registry = crate::registry::ToolRegistry::new(std::path::Path::new("."));
        for name in LOOK_TOOLS {
            let tool = registry
                .get(name)
                .unwrap_or_else(|| panic!("{name} is on the look list and not in the registry"));
            assert!(
                matches!(
                    tool.category(),
                    crate::tools::ToolCategory::Read | crate::tools::ToolCategory::Document
                ),
                "{name} only looks, so it cannot be a {:?} tool",
                tool.category()
            );
        }
    }
}
