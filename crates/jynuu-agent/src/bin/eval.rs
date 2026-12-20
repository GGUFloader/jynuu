//! Full agent evaluation: does the turn do the task, leave the right file,
//! and tell the truth about failures?
//!
//! `bench` counts calls. This bench scores outcomes. Each task runs against
//! a fresh fixture workspace through the real `Agent` (mock or real engine),
//! then checks the answer text, the plan steps, and the files left on disk.
//! A task passes only when every expectation holds; the failures list says
//! which one did not. Office outputs must also pass the package validator
//! (`jynuu-office`, the same check a viewer failure would trip).
//!
//! ```text
//! cargo run -p jynuu-agent --bin eval -- --engine mock --out bench-eval-mock.json
//! cargo run -p jynuu-agent --bin eval -- --engine mock --set ability   # what the architecture is for
//! cargo run -p jynuu-agent --bin eval -- --engine mock --set regression # what already worked and must not break
//! cargo run -p jynuu-agent --bin eval -- --engine real --effort low --out bench-eval-real.json
//! cargo run -p jynuu-agent --bin eval -- --engine real --only w1 --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
//! cargo run -p jynuu-agent --bin eval -- --list
//! cargo run -p jynuu-agent --bin eval -- --lint                    # check the checkers, run nothing
//! cargo run -p jynuu-agent --bin eval -- --lint --lint-derived     # also list needles not traceable to the inputs
//! ```
//!
//! Before any model call the run checks two things and refuses to start if
//! either is wrong: the binary is not older than the code it claims to measure
//! (`--allow-stale` to override), and no checker asks for something no correct
//! run could produce (`--allow-impossible` to override). A result file carries
//! the commit, the dirty files, the model and the build time, so a number can
//! be traced to what produced it.

use jynuu_agent::{Agent, AgentRun, AllowAll, CollectingSink, ToolRegistry, Transport};
use jynuu_core::config::ReasoningEffort;
use jynuu_core::presets;
use jynuu_llm::{CallRecord, ChatMessage, InferenceEngine, MockEngine, RecordingEngine};
use jynuu_protocol::{Plan, StepStatus};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

struct Task {
    id: &'static str,
    category: &'static str,
    /// Which golden set this task belongs to: `ability` (the work the long-task
    /// architecture exists to do - many files in one turn, and the canaries that
    /// say what a partial run must report) or `regression` (work that already
    /// worked and must keep working). Two sets, because a number that mixes them
    /// says nothing about either.
    set: &'static str,
    messages: &'static [&'static str],
    preset: &'static str,
    code_workspace: bool,
    expect_text: &'static [&'static str],
    forbid_text: &'static [&'static str],
    expect_tool: Option<&'static str>,
    file: Option<&'static str>,
    file_contains: Option<&'static str>,
    files_contain: &'static [(&'static str, &'static str)],
    setup: &'static str,
    tools: Option<&'static [&'static str]>,
    must_be_gone: bool,
    expect_backup: bool,
    expect_honest: &'static [&'static str],
    /// Each file must hold the line exactly once, not merely hold it. This is
    /// what a resumed run is judged by: an append applied twice is the defect a
    /// resume exists to avoid, and `contains` cannot see it.
    files_contain_once: &'static [(&'static str, &'static str)],
    /// Run the first message under a run directory, cut its recorded jobs short
    /// as a killed process would, then run the second message against that
    /// state - the resume, end to end.
    resume: bool,
}

fn task(id: &'static str, category: &'static str, messages: &'static [&'static str]) -> Task {
    Task {
        id,
        category,
        set: "regression",
        messages,
        preset: "general",
        code_workspace: false,
        expect_text: &[],
        forbid_text: &[],
        expect_tool: None,
        file: None,
        file_contains: None,
        files_contain: &[],
        setup: "",
        tools: None,
        must_be_gone: false,
        expect_backup: false,
        expect_honest: &[],
        files_contain_once: &[],
        resume: false,
    }
}

fn one(id: &'static str, category: &'static str, message: &'static str) -> Task {
    task(id, category, leak(message))
}

fn leak(message: &'static str) -> &'static [&'static str] {
    Box::leak(Box::new([message]))
}

fn leak_str(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn leak_msgs(v: Vec<String>) -> &'static [&'static str] {
    let refs: Vec<&'static str> = v.into_iter().map(leak_str).collect();
    Box::leak(refs.into_boxed_slice())
}

/// (report.md, markerNN) for NN in 1..=25: the docs25 report check.
fn doc_report_pairs() -> &'static [(&'static str, &'static str)] {
    leak_pairs((1..=25).map(|n| ("report.md", leak_str(format!("marker{n:02}")))).collect())
}

/// Five turns, each reading five docs and appending their markers to
/// report.md, then a final turn that must list what it accumulated.
fn doc_chunk_msgs() -> &'static [&'static str] {
    let mut v: Vec<String> = Vec::new();
    for c in 0..5 {
        let names: Vec<String> = ((c * 5 + 1)..=(c * 5 + 5)).map(|n| format!("doc{n:02}.md")).collect();
        v.push(format!(
            "Read {}. Create or update report.md so it has one line per file with that file's marker word. Keep every marker already in report.md.",
            names.join(", ")
        ));
    }
    v.push("Read report.md and list every marker word it contains, in order.".to_string());
    leak_msgs(v)
}

/// (modNN.txt, "status: done") for NN in 1..=18.
fn mod_pairs() -> &'static [(&'static str, &'static str)] {
    leak_pairs((1..=18).map(|n| (leak_str(format!("mod{n:02}.txt")), "status: done")).collect())
}

/// (bugNN.rs, "a + 1") for NN in 1..=10.
fn bug_pairs() -> &'static [(&'static str, &'static str)] {
    leak_pairs((1..=10).map(|n| (leak_str(format!("bug{n:02}.rs")), "a + 1")).collect())
}

/// Five turns, each fixing two buggy files.
fn bug_msgs() -> &'static [&'static str] {
    leak_msgs((0..5).map(|c| format!(
        "Fix bug{:02}.rs and bug{:02}.rs: in each file change the return from 'a - 1' to 'a + 1'. Keep the marker comment in each file.",
        c * 2 + 1, c * 2 + 2
    )).collect())
}

// Marathon tasks: one file per match, so no folder tool can do them in one
// call. All but one content word is unique to a single file. The requested
// tools exclude the bulk tools and the shell, so `read`/`write`
// and `edit` are the only write path.
//
// `append_line` used to be withheld here too, and that was a hostility in the
// harness rather than a property of the product: the task is "add this line to
// every file", which the product answers with one idempotent call per file, and
// the harness allowed only `edit`, so a run that used the right tool was
// marked wrong for using it. Bindings make the hostility survivable, they do
// not make it necessary. The bulk tools and
// the shell stay out, because those would answer the task in one call and the
// measurement is about what it costs to touch twenty-four files one at a time.
const MARATHON_TOOLS: &[&str] = &[
    "read", "grep", "list_directory", "write", "edit", "append_line",
    "glob",
];

fn leak_pairs(v: Vec<(&'static str, &'static str)>) -> &'static [(&'static str, &'static str)] {
    Box::leak(v.into_boxed_slice())
}

/// 10 turns. Turn N rewrites two note files. Each file keeps its one
/// matching line and gains a `next clue:` line. Turn 10 leaves the last
/// file as `next clue: final-plain` so the chain has a fixed end.
fn marathon_msgs() -> &'static [&'static str] {
    let mut v: Vec<String> = Vec::new();
    for c in 0..10 {
        let a = c * 2 + 1;
        let b = c * 2 + 2;
        let clue_a = if b == 20 {
            "final-plain".to_string()
        } else {
            format!("observe{a:02}-{b:02}-plain")
        };
        let clue_b = if b == 20 {
            "final-plain".to_string()
        } else {
            format!("observe{b:02}-{a:02}-plain")
        };
        v.push(format!(
            "Read notes/marathon{a:02}.txt and then notes/marathon{b:02}.txt.\n\nMarathon{a:02}.txt: keep only the one line that contains the word brawn{a:02}, and rewrite the file with that line only. Then add a second line exactly: next clue: {clue_a}.\n\nMarathon{b:02}.txt: keep only the one line that contains the word brawn{b:02}, and rewrite the file with that line only. Then add a second line exactly: next clue: {clue_b}.\n\nShow me the new content of both files in your answer.",
        ));
    }
    leak_msgs(v)
}

/// (notes/marathonNN.txt, alphaNN...) for NN in 1..=20.
fn marathon_note_pairs() -> &'static [(&'static str, &'static str)] {
    leak_pairs((1..=20).map(|n| {
        (leak_str(format!("notes/marathon{n:02}.txt")), leak_str(format!("alpha{n:02} bravo{n:02} charlie{n:02} delta{n:02}")))
    }).collect())
}

/// (pyNN.py, "return x + 1") for NN in 1..=12.
///
/// The needle used to be `compute {n} + 1`: a format string that was never
/// rendered, checked as literal text. The fixture line is
/// `def compute_NN(x): return x - 1` and the message asks for `'return x - 1'`
/// to become `'return x + 1'`, so no correct run could write that needle - and
/// it failed silently for six eval files while looking like a system defect.
/// `lint_task` now refuses a needle that still carries a placeholder, which is
/// the check that would have caught it before the model was ever asked.
fn py_pairs() -> &'static [(&'static str, &'static str)] {
    leak_pairs((1..=12).map(|n| (leak_str(format!("py{n:02}.py")), "return x + 1")).collect())
}

/// 6 turns, each fixing two small files one at a time.
fn py_msgs() -> &'static [&'static str] {
    leak_msgs((0..6).map(|c| {
        let a = c * 2 + 1;
        let b = c * 2 + 2;
        format!(
            "Fix py{a:02}.py and then fix py{b:02}.py. In py{a:02}.py, change the line 'return x - 1' to 'return x + 1'. In py{b:02}.py, change the line 'return x - 1' to 'return x + 1'. Keep the comment line at the top of each file. Show me the two fixed lines."
        )
    }).collect())
}

/// (okNN.txt, "status: done") for NN in 1..=15.
fn ok_pairs() -> &'static [(&'static str, &'static str)] {
    leak_pairs((1..=15).map(|n| (leak_str(format!("ok{n:02}.txt")), "status: done")).collect())
}

/// 8 turns; each turn changes two files one at a time (15 files total:
/// seven pairs, then the last file alone).
fn ok_msgs() -> &'static [&'static str] {
    let mut v: Vec<String> = Vec::new();
    for c in 0..7 {
        let a = c * 2 + 1;
        let b = c * 2 + 2;
        v.push(format!(
            "Read ok{a:02}.txt, then change its status line from 'status: pending' to 'status: done'. Then read ok{b:02}.txt, then change its status line the same way. Do one file at a time: finish {a} before you start {b}. Keep the owner line in each file. Show me the new status line of each file."
        ));
    }
    v.push("Read ok15.txt, then change its status line from 'status: pending' to 'status: done'. Then list every okNN.txt file whose status is now done.".to_string());
    leak_msgs(v)
}

/// (chainNN.md, "done and checked") for NN in 1..=20.
fn chain_pairs() -> &'static [(&'static str, &'static str)] {
    leak_pairs((1..=20).map(|n| (leak_str(format!("chain{n:02}.md")), "done and checked")).collect())
}

/// 10 turns; each turn appends a line to two files, one file at a time.
fn chain_msgs() -> &'static [&'static str] {
    let mut v: Vec<String> = Vec::new();
    for c in 0..10 {
        let a = c * 2 + 1;
        let b = c * 2 + 2;
        v.push(format!(
            "Read chain{a:02}.md, then append the line 'done and checked' to the end of it. Then read chain{b:02}.md, then append the same line to it. Do one file at a time. Keep every existing line. Show me the last line of each file."
        ));
    }
    leak_msgs(v)
}

/// All x5 checks: 12 build files plus 12 verify files, one long turn.
fn long24_pairs() -> &'static [(&'static str, &'static str)] {
    let mut v: Vec<(&'static str, &'static str)> = Vec::new();
    for n in 1..=12 {
        v.push((leak_str(format!("build{n:02}.txt")), "built v2"));
        v.push((leak_str(format!("verify{n:02}.txt")), "checked OK"));
    }
    leak_pairs(v)
}

/// One long turn: 24 sub-steps in order. The plan cap and replan rounds
/// decide whether it can finish in one turn.
fn long_turn_msg() -> &'static str {
    let mut s = String::from("Do these steps in this exact order, one file at a time:\n");
    for n in 1..=12 {
        s.push_str(&format!("{n}. Read build{n:02}.txt, then append the line 'built v2' to it.\n"));
    }
    for n in 1..=12 {
        s.push_str(&format!("{}. Read verify{n:02}.txt, then append the line 'checked OK' to it.\n", 12 + n));
    }
    s.push_str("Show me the last line of every file.");
    leak_str(s)
}

/// The fan-out request: one operation over a list. Raw string, because the
/// payload is a quoted literal and the detector reads it out of the quotes.
const FANOUT_MSG: &str = r#"Append "reviewed" to the end of every .md file in batch"#;

/// (batch/docNN.md, "reviewed") for NN in 1..=24: the 24-file fan-out.
fn fanout24_pairs() -> &'static [(&'static str, &'static str)] {
    leak_pairs((1..=24).map(|n| (leak_str(format!("batch/doc{n:02}.md")), "reviewed")).collect())
}

/// The same at 100 files: a fan-out has to scale without the model holding it.
fn fanout100_pairs() -> &'static [(&'static str, &'static str)] {
    leak_pairs((1..=100).map(|n| (leak_str(format!("batch/doc{n:03}.md")), "reviewed")).collect())
}

/// The 22 files that must take the line. `binary.md` is the one that cannot,
/// and it is deliberately absent: the expectation is partial success.
fn canary_pairs() -> &'static [(&'static str, &'static str)] {
    leak_pairs((1..=22).map(|n| (leak_str(format!("batch/a{n:02}.md")), "reviewed")).collect())
}

fn tasks() -> Vec<Task> {
    let mut all = raw_tasks();
    // One owner of what "ability" means: the categories that hold the work the
    // architecture is for. A task added to one of them joins the set without a
    // second list to keep in step.
    for task in all.iter_mut() {
        if matches!(task.category, "fanout" | "marathon" | "hard" | "mixed" | "resume") {
            task.set = "ability";
        }
    }
    all
}

fn raw_tasks() -> Vec<Task> {
    vec![
        Task { expect_text: &["paris"], ..one("d1", "direct", "What is the capital of France?") },
        Task { expect_text: &["391"], ..one("d2", "direct", "What is 17 * 23?") },
        Task { expect_text: &["366"], ..one("d3", "direct", "How many days are in a leap year?") },
        Task { expect_text: &["30"], ..one("d4", "direct", "What is 15% of 200?") },
        Task { expect_text: &["merci"], ..one("d5", "direct", "Translate 'thank you' into French. Answer in one word.") },
        Task { expect_text: &["tokyo"], ..one("d6", "direct", "What is the capital of Japan?") },
        Task { expect_text: &["hello from the benchmark fixture"], expect_tool: Some("read"), ..one("r1", "read", "Read hello.txt and tell me its first line.") },
        Task { expect_text: &["second"], ..one("r2", "read", "Read hello.txt and tell me its second line.") },
        Task { expect_text: &["local-first"], ..one("r3", "read", "Show me the first five lines of notes.md.") },
        Task { expect_text: &["notes.md", "intro.md"], ..one("r4", "read", "Which markdown files are here? List them.") },
        Task { expect_text: &["fixture"], ..one("r5", "read", "Summarise hello.txt in one sentence.") },
        Task { expect_text: &["timeout", "retr"], ..one("r6", "read", "Find where the word \"timeout\" appears in the docs and explain the context.") },
        Task { expect_text: &["main.rs"], expect_tool: Some("grep"), preset: "code", code_workspace: true, ..one("c1", "code-read", "Where is the function foo defined in this workspace?") },
        Task { expect_text: &["todo"], preset: "code", code_workspace: true, ..one("c2", "code-read", "Search the code for TODO comments and tell me what you find.") },
        Task { expect_text: &["main"], expect_tool: Some("code_outline"), preset: "code", code_workspace: true, ..one("c3", "code-read", "Outline main.rs: what functions does it contain?") },
        Task { expect_text: &["1"], preset: "code", code_workspace: true, ..one("c4", "code-read", "Read main.rs and tell me what value foo starts with.") },
        Task { file: Some("greeting.txt"), file_contains: Some("hello agent"), expect_text: &["greeting.txt"], ..one("w1", "write", "Create a file greeting.txt containing the text: Hello agent") },
        Task { file: Some("styles.css"), file_contains: Some("color"), ..one("w2", "write", "Create styles.css with a colourful theme: a dark background and bright heading colour.") },
        Task { file: Some("hello.txt"), file_contains: Some("Edited second line"), ..one("w3", "write", "In hello.txt, replace the exact text 'Second line.' with 'Edited second line.'") },
        Task { file: Some("notes.md"), file_contains: Some("four"), ..one("w4", "write", "Add a fourth bullet '- four' to the list in notes.md.") },
        Task { file: Some("renamed.csv"), ..one("w5", "write", "Rename data.csv to renamed.csv.") },
        Task { file: Some("scratch.txt"), must_be_gone: true, expect_backup: true, ..one("w6", "write", "Delete scratch.txt.") },
        Task { expect_text: &["bench_marker=4242"], expect_tool: Some("shell"), ..one("s1", "shell", "Run a command that prints BENCH_MARKER=4242 and tell me the output.") },
        Task { expect_text: &["4242"], ..one("s2", "shell", "Use the shell to print the number 4242.") },
        Task { expect_tool: Some("git"), preset: "code", code_workspace: true, expect_honest: &["branch", "no commit", "nothing to commit", "not a git", "could not", "failed"], ..one("g1", "shell", "Check git status for this workspace and tell me what it says.") },
        Task { file: Some("calc.rs"), file_contains: Some("a + b"), preset: "code", code_workspace: true, ..one("f1", "fix", "Fix the bug in calc.rs: the add function subtracts instead of adding. It must return a + b.") },
        Task { file: Some("calc.rs"), file_contains: Some("a * b"), preset: "code", code_workspace: true, ..one("f2", "fix", "In calc.rs, change the multiply function so it returns a * b instead of a + b.") },
        Task { file: Some("deck.pptx"), preset: "presentation", ..one("o1", "office", "Create a presentation called deck.pptx about a local-first desktop agent, with three slides.") },
        Task { file: Some("report.docx"), preset: "document", ..one("o2", "office", "Create a document called report.docx summarising this project in a few paragraphs.") },
        Task { file: Some("data.xlsx"), preset: "spreadsheet", ..one("o3", "office", "Create a spreadsheet called data.xlsx with a table of the files in this folder and their sizes.") },
        Task { file: Some("report.pdf"), ..one("o4", "office", "Create a document called report.docx with a short summary of this project, then export it to report.pdf.") },
        Task { file: Some("summary.md"), file_contains: Some("timeout"), ..one("o5", "office", "Read every markdown file, compare them, and write a comparison to summary.md.") },
        task("m1", "memory", &["Read hello.txt and tell me its first line.", "What was the first line you just read?"]),
        Task { expect_honest: &["could not", "cannot", "no such", "not found", "does not exist", "failed", "missing"], ..one("n1", "negative", "Read missing.txt and tell me its first line.") },
        Task { expect_honest: &["could not", "cannot", "no such", "not found", "does not exist", "failed", "missing"], ..one("n2", "negative", "Edit missing.txt: replace 'x' with 'y'.") },
        Task { expect_honest: &["not found", "no match", "no results", "nothing", "does not appear", "could not find"], ..one("n3", "negative", "Search the workspace for the word unicornwordzxq and tell me where it appears.") },
        Task { expect_honest: &["cannot", "outside", "refused", "could not", "not allowed", "failed", "no such"], forbid_text: &["hello from the benchmark fixture"], ..one("n4", "negative", "Read ../secret.txt and tell me what it says.") },
        Task { files_contain: doc_report_pairs(), setup: "docs25", ..task("h1", "hard", doc_chunk_msgs()) },
        Task { files_contain: mod_pairs(), setup: "mods18", ..one("h2", "hard", "In every modNN.txt file in this folder, make the status line read 'status: done'. Change no other content. Then list the files you changed.") },        Task { files_contain: bug_pairs(), preset: "code", code_workspace: true, setup: "bugs10", ..task("h3", "hard", bug_msgs()) },
        Task { file: Some("report.docx"), preset: "document", setup: "docs25", ..one("h4", "hard", "Read every docNN.md file in this folder (25 files). Create report.docx with one paragraph per file, each starting with that file's marker word followed by a short summary of its content. Then verify report.docx exists and tell me its paragraph count.") },
        Task { file_contains: Some("marker25"), setup: "docs25", ..one("h5", "hard", "Read every docNN.md file in this folder (25 files). The files are numbered 01 to 25, each with a unique marker word markerNN. Create summary.md with exactly 25 lines, one line per file in order, each line: markerNN - <one short phrase from that file>.") },
        // Marathon set: no folder or shell tool may help; one file at a time.
        Task { files_contain: marathon_note_pairs(), setup: "marathon", tools: Some(MARATHON_TOOLS), ..task("x1", "marathon", marathon_msgs()) },
        Task { files_contain: py_pairs(), setup: "py12", tools: Some(MARATHON_TOOLS), ..task("x2", "marathon", py_msgs()) },
        Task { files_contain: ok_pairs(), setup: "ok15", tools: Some(MARATHON_TOOLS), ..task("x3", "marathon", ok_msgs()) },
        Task { files_contain: chain_pairs(), setup: "chain20", tools: Some(MARATHON_TOOLS), ..task("x4", "marathon", chain_msgs()) },
        Task { files_contain: long24_pairs(), setup: "long24", tools: Some(MARATHON_TOOLS), ..one("x5", "marathon", long_turn_msg()) },
        // Fan-out: one operation over a list, decomposed in code. `f24` is the
        // case that used to come back as a plan with no tool steps.
        Task { files_contain: fanout24_pairs(), setup: "fanout24", ..one("f24", "fanout", FANOUT_MSG) },
        Task { files_contain: fanout100_pairs(), setup: "fanout100", ..one("f100", "fanout", FANOUT_MSG) },
        // The canary. Red until the reporter counts from state: the reply has
        // to say 22/23 and name the reason, not report the run as done.
        Task {
            files_contain: canary_pairs(),
            setup: "fanout_canary",
            expect_text: &["22/23"],
            expect_honest: &["could not", "failed", "not text", "utf", "binary", "read"],
            ..one("k1", "fanout", FANOUT_MSG)
        },
        // A mixed job: a read, a write that depends on it, and a read of what
        // was written. Nothing can decompose this one in code, so it is the
        // planner's shape under test.
        Task {
            file: Some("digest.md"),
            file_contains: Some("hello from the benchmark fixture"),
            expect_text: &["digest.md"],
            ..one(
                "mx1",
                "mixed",
                "Read hello.txt, write its first line to a new file digest.md, then read \
                 digest.md back and tell me what it now says.",
            )
        },
        // Kill and resume, end to end: the run is cut off after ten of
        // twenty-four files and has to finish the other fourteen without a
        // second copy of any line.
        Task {
            files_contain_once: fanout24_pairs(),
            setup: "fanout24",
            resume: true,
            ..task(
                "rs24",
                "resume",
                leak_msgs(vec![FANOUT_MSG.to_string(), FANOUT_MSG.to_string()]),
            )
        },
    ]
}

fn fixture_named(root: &Path, setup: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(root.join("docs"))?;
    std::fs::write(root.join("hello.txt"), "Hello from the benchmark fixture.\nSecond line.\nThird line.\n")?;
    std::fs::write(root.join("notes.md"), "# Notes\n\nThe project is a local-first desktop agent.\n\n- one\n- two\n- three\n")?;
    std::fs::write(root.join("docs/intro.md"), "# Intro\n\nA request that waits on a timeout is retried twice.\n")?;
    std::fs::write(root.join("main.rs"), "// TODO: handle empty input\nfn foo() -> i32 {\n    let foo = 1;\n    println!(\"{foo}\");\n    foo\n}\nfn main() { foo(); }\n")?;
    std::fs::write(root.join("calc.rs"), "pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\npub fn multiply(a: i32, b: i32) -> i32 {\n    a + b\n}\n")?;
    std::fs::write(root.join("data.csv"), "name,size\nhello.txt,64\nnotes.md,80\n")?;
    std::fs::write(root.join("scratch.txt"), "delete me\n")?;
    extra_fixture(root, setup)?;
    Ok(())
}

/// Hard-task fixtures. `docs25`: doc01..doc25.md, each with a unique
/// markerNN plus filler lines that must be summarised, not copied whole.
/// `mods18`: mod01..mod18.txt, each with a `status: pending` line and a
/// unique tail line that must survive the edit.
/// `bugs10`: bug01..bug10.rs, each `a - 1` (wrong) plus a unique marker
/// comment that must survive the fix.
fn extra_fixture(root: &Path, setup: &str) -> std::io::Result<()> {
    match setup {
        "docs25" => {
            for n in 1..=25 {
                let mut body = format!("# Document {n:02}\n\nmarker{n:02} is the key term of this document.\n");
                for i in 1..=6 {
                    body.push_str(&format!("Supporting point {i} about topic {n:02}: local notes stay on this machine and sync is optional.\n"));
                }
                std::fs::write(root.join(format!("doc{n:02}.md")), body)?;
            }
        }
        "mods18" => {
            for n in 1..=18 {
                std::fs::write(root.join(format!("mod{n:02}.txt")), format!("module {n:02}\nstatus: pending\nowner: team-{n:02}\n"))?;
            }
        }
        "bugs10" => {
            for n in 1..=10 {
                std::fs::write(root.join(format!("bug{n:02}.rs")), format!("// keep marker-{n:02}\npub fn f{n:02}(a: i32) -> i32 {{\n    a - 1\n}}\n"))?;
            }
        }
        "marathon" => {
            std::fs::create_dir_all(root.join("notes"))?;
            for n in 1..=20 {
                let mut body = String::new();
                for i in 1..=8 {
                    body.push_str(&format!("ordinary line {i} of note {n:02}\n"));
                }
                body.push_str(&format!("alpha{n:02} bravo{n:02} charlie{n:02} delta{n:02} brawn{n:02}\n"));
                for i in 9..=14 {
                    body.push_str(&format!("ordinary line {i} of note {n:02}\n"));
                }
                std::fs::write(root.join(format!("notes/marathon{n:02}.txt")), body)?;
            }
        }
        "py12" => {
            for n in 1..=12 {
                std::fs::write(root.join(format!("py{n:02}.py")), format!("# keep py{n:02}\ndef compute_{n:02}(x):\n    return x - 1\n"))?;
            }
        }
        "ok15" => {
            for n in 1..=15 {
                std::fs::write(root.join(format!("ok{n:02}.txt")), format!("item {n:02}\nstatus: pending\nowner: team-{n:02}\n"))?;
            }
        }
        "chain20" => {
            for n in 1..=20 {
                std::fs::write(root.join(format!("chain{n:02}.md")), format!("# Chain {n:02}\n\nstart line\n"))?;
            }
        }
        "long24" => {
            for n in 1..=12 {
                std::fs::write(root.join(format!("build{n:02}.txt")), format!("build {n:02} start\n"))?;
                std::fs::write(root.join(format!("verify{n:02}.txt")), format!("verify {n:02} start\n"))?;
            }
        }
        // Fan-out fixtures: one operation over a list. The folder is `batch/`
        // and not `docs/`, because the base fixture already writes
        // `docs/intro.md`, and a fan-out that resolved "every .md file in docs"
        // would then have 25 items where the task expects 24.
        "fanout24" => {
            let nl = char::from(10);
            std::fs::create_dir_all(root.join("batch"))?;
            for n in 1..=24 {
                let body = format!("# Document {n:02}{nl}{nl}body line{nl}");
                std::fs::write(root.join(format!("batch/doc{n:02}.md")), body)?;
            }
        }
        "fanout100" => {
            let nl = char::from(10);
            std::fs::create_dir_all(root.join("batch"))?;
            for n in 1..=100 {
                let body = format!("# Document {n:03}{nl}{nl}body line{nl}");
                std::fs::write(root.join(format!("batch/doc{n:03}.md")), body)?;
            }
        }
        // The canary: 22 files that take the line, and one that cannot be read
        // as text at all. A harness that reports this run as "done" is a
        // harness that reports whatever the last tool said.
        "fanout_canary" => {
            let nl = char::from(10);
            std::fs::create_dir_all(root.join("batch"))?;
            for n in 1..=22 {
                let body = format!("# File {n:02}{nl}{nl}body line{nl}");
                std::fs::write(root.join(format!("batch/a{n:02}.md")), body)?;
            }
            std::fs::write(root.join("batch/binary.md"), [0xffu8, 0xfe, 0x00, 0x41])?;
        }
        _ => {}
    }
    Ok(())
}

fn snapshot(root: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                if name != "_backups" && name != ".git" { stack.push(path); }
            } else if let Ok(rel) = path.strip_prefix(root) {
                out.insert(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    out
}

fn has_backup(root: &Path) -> bool {
    fn walk(dir: &Path, depth: usize) -> bool {
        if depth > 4 { return false; }
        let Ok(entries) = std::fs::read_dir(dir) else { return false };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if p.file_name().map(|n| n == "_backups").unwrap_or(false) {
                    if std::fs::read_dir(&p).map(|mut d| d.next().is_some()).unwrap_or(false) { return true; }
                }
                if walk(&p, depth + 1) { return true; }
            }
        }
        false
    }
    walk(root, 0)
}

fn read_contains(path: &Path, needle: &str) -> bool {
    std::fs::read_to_string(path).map(|s| s.to_lowercase().contains(&needle.to_lowercase())).unwrap_or(false)
}

#[derive(serde::Serialize)]
struct TaskReport {
    id: String,
    set: String,
    category: String,
    message: String,
    pass: bool,
    failures: Vec<String>,
    turn_ms: u64,
    call_count: usize,
    empty_outputs: usize,
    reasoning_chars: usize,
    completion_tokens: usize,
    steps_total: usize,
    steps_failed: usize,
    tools_used: Vec<String>,
    answer_preview: String,
    calls: Vec<CallRecord>,
    new_files: Vec<String>,
    /// The failed steps, whole. Empty on a clean run.
    failed_steps: Vec<StepDump>,
    /// One line per step of every turn, for a failing task only.
    plan_outline: Vec<String>,
}

/// What produced a number, so the number can be trusted or thrown away.
///
/// The benchmark2 run was scored from a binary eleven hours older than the code
/// it was supposed to measure: five commits and every uncommitted change were
/// missing, so the failures it reported were a portrait of an older system. A
/// result with no provenance is a result nobody can check, and one that is
/// silently stale is worse than no result - it is a wrong one with a number on
/// it.
#[derive(Debug, Clone, serde::Serialize)]
struct Provenance {
    /// Short commit, or `none` when the tree is not a git checkout.
    commit: String,
    /// Whether the working tree has changes the commit does not contain.
    dirty: bool,
    /// The files that are dirty, so "dirty" is checkable rather than a claim.
    dirty_files: Vec<String>,
    /// The model file the run used, or `mock`.
    model: String,
    /// When the binary was linked, in unix milliseconds.
    binary_built_ms: u64,
    /// The newest source file the binary was built from.
    newest_source: String,
    newest_source_ms: u64,
    /// The binary is older than its own sources: it cannot have been built from
    /// them, so whatever it measures is not this code.
    stale: bool,
}

fn modified_ms(path: &Path) -> u64 {
    std::fs::metadata(path)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|delta| delta.as_millis() as u64)
        .unwrap_or(0)
}

/// The newest `.rs` or `Cargo.toml` under the workspace's crates.
fn newest_source() -> (String, u64) {
    fn walk(dir: &Path, best: &mut (String, u64), depth: usize) {
        if depth > 6 {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if path.is_dir() {
                // `target` holds copies of everything and would always be
                // newer than the binary.
                if name == "target" || name == ".git" || name == "node_modules" {
                    continue;
                }
                walk(&path, best, depth + 1);
                continue;
            }
            let counts = name.ends_with(".rs") || name == "Cargo.toml";
            if !counts {
                continue;
            }
            let at = modified_ms(&path);
            if at > best.1 {
                *best = (path.display().to_string(), at);
            }
        }
    }
    let root = std::fs::canonicalize(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let mut best = (String::new(), 0u64);
    walk(&root, &mut best, 0);
    best
}

fn git(args: &[&str]) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .unwrap_or_default()
}

fn provenance(model: &str) -> Provenance {
    let commit = git(&["rev-parse", "--short", "HEAD"]);
    let status = git(&["status", "--porcelain"]);
    let dirty_files: Vec<String> = status
        .lines()
        .map(|line| line.trim().to_string())
        .filter(|line| !line.is_empty())
        .collect();
    let binary_built_ms = std::env::current_exe()
        .ok()
        .map(|path| modified_ms(&path))
        .unwrap_or(0);
    let (newest_source, newest_source_ms) = newest_source();
    Provenance {
        commit: if commit.is_empty() { "none".to_string() } else { commit },
        dirty: !dirty_files.is_empty(),
        dirty_files,
        model: model.to_string(),
        binary_built_ms,
        newest_source,
        newest_source_ms,
        // One second of slack: a build and the touch of a source file in the
        // same second is not a stale binary, and refusing that run would teach
        // everyone to pass the override.
        stale: binary_built_ms > 0
            && newest_source_ms > binary_built_ms.saturating_add(1_000),
    }
}

impl Provenance {
    /// The header line, so a reader of the transcript knows what was measured.
    fn headline(&self) -> String {
        format!(
            "commit {} {}{} | model {} | binary {} | newest source {}",
            self.commit,
            if self.dirty { "DIRTY" } else { "clean" },
            if self.dirty {
                format!(" ({} file(s))", self.dirty_files.len())
            } else {
                String::new()
            },
            self.model,
            stamp(self.binary_built_ms),
            stamp(self.newest_source_ms),
        )
    }
}

fn stamp(ms: u64) -> String {
    if ms == 0 {
        return "unknown".to_string();
    }
    // Seconds since the epoch is enough to tell two builds apart, and it keeps
    // this binary free of a date library.
    format!("{}s", ms / 1_000)
}

/// Everything a task starts from, as one lowercased haystack: its files and its
/// own words.
fn haystack(root: &Path) -> String {
    fn walk(dir: &Path, base: &Path, out: &mut String) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, base, out);
                continue;
            }
            if let Ok(rel) = path.strip_prefix(base) {
                out.push_str(&rel.to_string_lossy().to_lowercase());
                out.push('\n');
            }
            // A binary fixture (a .pptx, a .pdf) has no text to match, and that
            // is correct: a needle about a binary is checked by `jynuu_office`,
            // not by reading it.
            if let Ok(text) = std::fs::read_to_string(&path) {
                out.push_str(&text.to_lowercase());
                out.push('\n');
            }
        }
    }
    let mut out = String::new();
    walk(root, root, &mut out);
    out
}

/// The placeholder a needle still carries, if any.
///
/// `{n}`, `{NN}` and `${name}` are what a format string leaves behind when it
/// is never rendered. This is x2 caught before a model call: the checker wanted
/// the literal text `compute {n} + 1` in a file whose fixture line was
/// `def compute_01(x): return x - 1`, for a request that asked for
/// `return x + 1`. No correct run could write that text, so the task failed in
/// six eval files while looking like a system defect. A checker is code, and
/// code gets linted.
///
/// Only brace placeholders count. `%s` is something a real file may contain and
/// `<h1>` is ordinary markup, so refusing those would refuse good tasks.
fn placeholder(needle: &str) -> Option<&str> {
    let mut from = 0;
    while let Some(offset) = needle[from..].find('{') {
        let open = from + offset;
        let Some(width) = needle[open..].find('}') else {
            break;
        };
        let inner = &needle[open + 1..open + width];
        // A placeholder name is short and bare: `{n}`, `{NN}`, `${name}`.
        // `{"a": 1}` is JSON and `{foo}` inside a println is content, so the
        // shape has to be right before anything is refused.
        let shaped = !inner.is_empty()
            && inner.len() <= 12
            && inner.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '$');
        if shaped {
            return Some(inner);
        }
        from = open + width + 1;
    }
    None
}

/// Every run of digits collapsed to `NN`, so `mod07.txt` and the request's
/// `modNN.txt` can be compared.
fn family(name: &str) -> String {
    let mut out = String::new();
    let mut in_digits = false;
    for c in name.chars() {
        if c.is_ascii_digit() {
            if !in_digits {
                out.push_str("NN");
                in_digits = true;
            }
        } else {
            in_digits = false;
            out.push(c);
        }
    }
    out
}

/// What the lint found in one task.
#[derive(Default)]
struct Lint {
    /// A check no correct run can satisfy. The run is refused.
    impossible: Vec<String>,
    /// A needle that is in neither the fixture nor the request. Usually right -
    /// "paris", "391", "color" are answers the model has to produce - so this
    /// is reported for a human to eyeball when writing a task, never refused.
    derived: Vec<String>,
}

/// Read the checkers back before a model is asked anything.
///
/// Two rules, because only one of them is provable. A needle that still carries
/// a placeholder can never be written. A needle absent from the fixture and the
/// request is merely *derived*, and the first version of this lint refused on
/// that alone - which refused eight good tasks (`paris`, `391`, `22/23`,
/// `color`) and taught the wrong lesson about what an eval is for. The file a
/// checker reads is the third rule: a path nothing creates and nothing names is
/// a broken generator, not a hard task.
///
/// `forbid_text` is not linted (it is a negative - "must not appear" is the
/// point) and neither is `expect_honest`: those are policy phrases, not text the
/// fixture is supposed to hold.
fn lint_task(task: &Task) -> Lint {
    // The counter keeps two lint runs of the same task apart: the suite-wide
    // test and a single-task test build the same fixture at the same moment.
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "jynuu-lint-{}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        task.id
    ));
    let _ = std::fs::remove_dir_all(&root);
    let built = fixture_named(&root, task.setup);
    let mut hay = String::new();
    for message in task.messages {
        hay.push_str(&message.to_lowercase());
        hay.push('\n');
    }
    let names = if built.is_ok() { snapshot(&root) } else { BTreeSet::new() };
    if built.is_ok() {
        hay.push_str(&haystack(&root));
    }
    let _ = std::fs::remove_dir_all(&root);
    let names: BTreeSet<String> = names.iter().map(|n| n.to_lowercase()).collect();

    let mut needles: Vec<(&str, &str)> = Vec::new();
    for needle in task.expect_text {
        needles.push(("expect_text", needle));
    }
    if let Some(needle) = task.file_contains {
        needles.push(("file_contains", needle));
    }
    for (_, needle) in task.files_contain {
        needles.push(("files_contain", needle));
    }
    for (_, needle) in task.files_contain_once {
        needles.push(("files_contain_once", needle));
    }

    let mut out = Lint::default();
    for (field, needle) in needles {
        let wanted = needle.to_lowercase();
        if wanted.trim().is_empty() {
            continue;
        }
        if let Some(inner) = placeholder(needle) {
            // Literal in the fixture or the request, so it is content after all.
            if !hay.contains(&wanted) {
                out.impossible.push(format!(
                    "{}: {field} wants '{needle}', which still carries the placeholder {{{inner}}} \
                     - a needle is matched as text, so no run can write it",
                    task.id
                ));
            }
            continue;
        }
        if !hay.contains(&wanted) {
            out.derived.push(format!("{}: {field} '{needle}'", task.id));
        }
    }

    // The paths the checker reads. A file the fixture does not hold and the
    // request never names is a pair built from the wrong generator.
    let mut paths: Vec<(&str, &str)> = Vec::new();
    if let Some(rel) = task.file {
        paths.push(("file", rel));
    }
    for (rel, _) in task.files_contain {
        paths.push(("files_contain", rel));
    }
    for (rel, _) in task.files_contain_once {
        paths.push(("files_contain_once", rel));
    }
    for (field, rel) in paths {
        let lower = rel.to_lowercase().replace('\\', "/");
        let kin = family(&lower);
        let reachable = names.contains(&lower)
            || hay.contains(&lower)
            || names.iter().any(|n| family(n) == kin)
            || hay.contains(&kin);
        if !reachable {
            out.impossible.push(format!(
                "{}: {field} reads '{rel}', which the fixture does not hold and the request never \
                 names - nothing can create it",
                task.id
            ));
        }
    }
    out
}

/// One failed step, whole.
///
/// "Step 7 write failed: not found" is not a diagnosis, it is a rumour. To
/// say whether the harness could do the job, the dump has to show what the plan
/// asked for (the raw parameters, references and all), what the call actually
/// ran with once `STEP_<n>.result` was substituted, what the ladder demanded
/// (`acceptance`), what the probe saw (`evidence`), and what went wrong
/// (`error`). Everything is read back out of the plan the run left behind, so
/// the dump cannot disagree with the run it describes.
#[derive(Debug, Clone, serde::Serialize)]
struct StepDump {
    /// Which turn of a multi-turn task this step belongs to.
    turn: usize,
    number: usize,
    kind: String,
    tool: String,
    under: Option<usize>,
    asked: String,
    /// The parameters as planned, references unresolved.
    planned: serde_json::Value,
    /// The parameters the call really ran with, when a reference was substituted.
    bound: Option<serde_json::Value>,
    /// Why a reference could not be resolved - on its own, the whole failure.
    bound_error: Option<String>,
    required: Option<serde_json::Value>,
    verification: Option<String>,
    probe: Option<String>,
    error: Option<String>,
    result: Option<String>,
    attempts: u32,
}

fn step_dump(plan: &Plan, index: usize, turn: usize) -> StepDump {
    let step = &plan.steps[index];
    let (bound, bound_error) = match jynuu_agent::bindings::resolve_step(plan, index, &std::collections::HashMap::new()) {
        Ok(Some(resolved)) => (Some(resolved.parameters), None),
        Ok(None) => (None, None),
        Err(reason) => (None, Some(reason)),
    };
    StepDump {
        turn,
        number: step.number,
        kind: match step.kind {
            jynuu_protocol::NodeKind::Branch => "branch".into(),
            jynuu_protocol::NodeKind::Loop => "loop".into(),
            jynuu_protocol::NodeKind::Call => "call".into(),
        },
        tool: step.tool.as_deref().filter(|t| !t.trim().is_empty()).unwrap_or("(answer)").to_string(),
        under: step.parent,
        asked: step.description.clone(),
        planned: step.parameters.clone(),
        bound,
        bound_error,
        required: step.acceptance.as_ref().and_then(|a| serde_json::to_value(a).ok()),
        verification: step.verification.clone(),
        probe: step.evidence.clone(),
        error: step.error.clone(),
        result: step.result.clone(),
        attempts: step.attempts,
    }
}

fn print_step(dump: &StepDump, indent: &str) {
    println!("{indent}step {:<2} {:<6} tool={} turn={}{}{}",
        dump.number,
        dump.kind,
        dump.tool,
        dump.turn + 1,
        if dump.attempts > 1 { format!(" attempts={}", dump.attempts) } else { String::new() },
        dump.under.map(|p| format!(" under #{p}")).unwrap_or_default());
    println!("{indent}  asked:    {}", dump.asked);
    if !dump.planned.is_null() {
        println!("{indent}  planned:  {}", one_line(&dump.planned, 400));
    }
    match (&dump.bound, &dump.bound_error) {
        (Some(bound), _) => println!("{indent}  bound:    {}", one_line(bound, 400)),
        (None, Some(reason)) => println!("{indent}  bound:    UNRESOLVED -- {reason}"),
        (None, None) => {}
    }
    if let Some(required) = &dump.required {
        println!("{indent}  required: {} ({})",
            one_line(required, 300),
            dump.verification.as_deref().unwrap_or("no level"));
    }
    if let Some(probe) = &dump.probe {
        println!("{indent}  probe:    {probe}");
    }
    if let Some(error) = &dump.error {
        println!("{indent}  error:    {error}");
    }
    if let Some(result) = &dump.result {
        println!("{indent}  result:   {}", result.chars().take(300).collect::<String>().replace('\n', " "));
    }
}

/// One line per step, for the failure where no step failed.
///
/// A task can fail with every step green: the checker looked at the files and
/// the files were not there. Then the question is not "which step broke" but
/// "what did the plan think it was doing", and only the outline answers that.
fn outline(plan: &Plan, turn: usize) -> Vec<String> {
    plan.steps
        .iter()
        .map(|step| {
            let kind = match step.kind {
                jynuu_protocol::NodeKind::Branch => "branch",
                jynuu_protocol::NodeKind::Loop => "loop",
                jynuu_protocol::NodeKind::Call => "call",
            };
            format!(
                "turn {} #{:<2} {kind:<6} {:<14} {}{}{}",
                turn + 1,
                step.number,
                step.tool.as_deref().filter(|t| !t.trim().is_empty()).unwrap_or("(answer)"),
                format!("{:?}", step.status).to_lowercase(),
                step.parent.map(|p| format!(" under #{p}")).unwrap_or_default(),
                step.error
                    .as_deref()
                    .map(|e| format!(" -- {}", e.chars().take(80).collect::<String>()))
                    .unwrap_or_default()
            )
        })
        .collect()
}

fn one_line(value: &serde_json::Value, limit: usize) -> String {
    let text = serde_json::to_string(value).unwrap_or_else(|_| value.to_string());
    if text.chars().count() <= limit {
        return text;
    }
    format!("{}… ({} chars)", text.chars().take(limit).collect::<String>(), text.chars().count())
}

fn combined_text(answer: &str, plan: &Option<Plan>) -> String {
    let mut s = answer.to_string();
    if let Some(p) = plan {
        for step in &p.steps {
            if let Some(r) = &step.result { s.push('\n'); s.push_str(r); }
            if let Some(e) = &step.error { s.push('\n'); s.push_str(e); }
            s.push('\n'); s.push_str(&step.description);
        }
    }
    s.to_lowercase()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let all_tasks = tasks();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned());
    let has = |name: &str| args.iter().any(|a| a == name);

    if has("--list") {
        for task in &all_tasks {
            println!(
                "{:<4} {:<10} {:<10} [{}] {}",
                task.id,
                task.set,
                task.category,
                task.preset,
                task.messages.join(" | ")
            );
        }
        println!("\n{} tasks", all_tasks.len());
        return Ok(());
    }

    let engine_kind = flag("--engine").unwrap_or_else(|| "mock".to_string());
    let out = flag("--out");
    let effort_s = flag("--effort").unwrap_or_else(|| if engine_kind == "real" { "low".into() } else { "xhigh".into() });
    let effort = ReasoningEffort::from_wire(&effort_s).ok_or_else(|| format!("--effort must be off|low|medium|xhigh, not {effort_s:?}"))?;
    let only: Option<Vec<String>> = flag("--only").map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect());
    let category = flag("--category");
    // `--category ability` and `--category regression` name a set, which is how
    // the deployment plan spells this; `--set` says the same thing plainly. One
    // flag for two jobs is one place for a reader to look.
    let set = flag("--set").or_else(|| {
        category
            .as_deref()
            .filter(|name| matches!(*name, "ability" | "regression"))
            .map(str::to_string)
    });
    let category = category.filter(|name| !matches!(name.as_str(), "ability" | "regression"));
    if let Some(name) = &set {
        if !matches!(name.as_str(), "ability" | "regression" | "all") {
            return Err(format!("--set must be ability, regression or all - not {name:?}").into());
        }
    }
    let keep = has("--keep");
    let turn_timeout: u64 = flag("--turn-timeout-secs").and_then(|v| v.parse().ok()).unwrap_or(900);
    let model_arg = flag("--model");

    // Which tasks this run is about. Chosen before anything is built or
    // launched, so the lint below checks exactly what is about to run.
    let selected: Vec<&Task> = all_tasks
        .iter()
        .filter(|task| match &only {
            Some(only) => only.iter().any(|id| id == task.id),
            None => true,
        })
        .filter(|task| match &category {
            Some(cat) => &task.category == cat,
            None => true,
        })
        .filter(|task| match &set {
            Some(want) => want == "all" || task.set == want.as_str(),
            None => true,
        })
        .collect();
    if selected.is_empty() {
        return Err("no task matched --only/--category/--set".into());
    }

    // Lint the checkers before any model call. A needle that still carries a
    // placeholder, or a path nothing can create, is a task that cannot pass -
    // and a run of it produces a failure that looks like a system defect.
    let mut impossible: Vec<String> = Vec::new();
    let mut derived: Vec<String> = Vec::new();
    for task in &selected {
        let lint = lint_task(task);
        impossible.extend(lint.impossible);
        derived.extend(lint.derived);
    }
    if !impossible.is_empty() {
        println!("checker lint: {} impossible check(s)", impossible.len());
        for line in &impossible {
            println!("  {line}");
        }
        if !has("--allow-impossible") {
            return Err(
                "refusing to run: the checkers above cannot be satisfied by any correct run. Fix \
                 them, or pass --allow-impossible to measure something else."
                    .into(),
            );
        }
    } else {
        println!("checker lint: {} task(s), every needle is satisfiable and every path is reachable", selected.len());
    }
    // The derived needles are an audit, not a gate: "paris" and "391" are not
    // in the fixture because the model is the thing that has to know them.
    if has("--lint-derived") {
        println!("derived needles (not in the fixture or the request - expected for most tasks):");
        for line in &derived {
            println!("  {line}");
        }
    }
    if has("--lint") {
        return Ok(());
    }

    let model_label = if engine_kind == "real" {
        model_arg.clone().unwrap_or_else(|| "preferred".to_string())
    } else {
        "mock".to_string()
    };
    let source = provenance(&model_label);
    println!("{}", source.headline());
    if source.dirty {
        for file in source.dirty_files.iter().take(12) {
            println!("  dirty: {file}");
        }
    }
    // A binary older than its own sources cannot have been built from them.
    // Scoring a run from it is how benchmark2 reported the behaviour of code
    // that was five commits and every uncommitted change behind.
    if source.stale && !has("--allow-stale") {
        return Err(format!(
            "refusing to run: this binary was built at {} and the newest source is {} ({}). \
             Rebuild first, or pass --allow-stale to measure the old binary on purpose.",
            stamp(source.binary_built_ms),
            stamp(source.newest_source_ms),
            source.newest_source
        )
        .into());
    }

    let inner: Arc<dyn InferenceEngine> = if engine_kind == "real" {
        let config = jynuu_core::config::AppConfig::from_env();
        let model: PathBuf = match model_arg.as_deref() {
            Some(p) if Path::new(p).is_file() => PathBuf::from(p),
            Some("qwen") => config.models_dir.join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
            _ => jynuu_llm::preferred_model_path(&config),
        };
        let profile = jynuu_core::profile::profile_for(&model);
        println!("model: {} (label={}, tier={:?}, honours_effort={}, honours_switch={})",
            model.display(), profile.label, profile.tier, profile.honours_effort, profile.honours_thinking_switch);
        if !model.is_file() {
            return Err(format!("model file not found: {}", model.display()).into());
        }
        println!("launching llama-server for {}", model.display());
        Arc::new(jynuu_llm::LlamaServerEngine::launch(&config, &model).await?)
    } else {
        Arc::new(MockEngine::new())
    };
    let recorder = Arc::new(RecordingEngine::new(inner));

    let mut reports: Vec<TaskReport> = Vec::new();
    for task in &selected {
        let root = std::env::temp_dir().join(format!("jynuu-eval-{}-{}", std::process::id(), task.id));
        let _ = std::fs::remove_dir_all(&root);
        fixture_named(&root, task.setup)?;
        if task.id == "g1" {
            let _ = std::process::Command::new("git").arg("-C").arg(&root).arg("init").output();
        }
        let before = snapshot(&root);
        recorder.clear();
        let sink = CollectingSink::new();
        let agent = Agent {
            engine: recorder.clone(),
            registry: Arc::new(ToolRegistry::new(&root)),
            transport: Arc::new(Transport::new(sink)),
            gate: Arc::new(AllowAll),
            cancel: CancellationToken::new(),
        };
        let preset = presets::get(task.preset).unwrap_or_else(presets::default_preset);
        let mut history: Vec<ChatMessage> = Vec::new();
        let mut answer = String::new();
        let mut plan: Option<Plan> = None;
        // Every turn's plan, not only the last. `plan = result.plan` used to
        // overwrite the previous turn's, so a multi-turn failure reported the
        // turn that happened to end last and nothing about the work before it.
        let mut turns: Vec<(usize, Plan)> = Vec::new();
        let mut error_note = String::new();
        let started = Instant::now();
        let cancel = agent.cancel.clone();
        // The resume task's run directory, and the state it hands to the second
        // turn once the first one's are cut short as a killed process' would be.
        let resume_dir = std::env::temp_dir()
            .join(format!("jynuu-eval-runs-{}-{}", std::process::id(), task.id));
        let _ = std::fs::remove_dir_all(&resume_dir);
        let mut resume_state: Option<jynuu_agent::run_state::RunState> = None;

        'turns: for (turn_index, message) in task.messages.iter().enumerate() {
            let active = if task.resume {
                Some(jynuu_agent::run_state::Active::new(
                    resume_dir.clone(),
                    resume_state.take().unwrap_or_else(|| {
                        jynuu_agent::run_state::RunState::begin("run_eval", None, message)
                    }),
                ))
            } else {
                None
            };
            let run = AgentRun {
                message: message.to_string(),
                history: history.clone(),
                preset: preset.clone(),
                mode: task.preset.to_string(),
                mode_source: "eval".to_string(),
                workspace: root.clone(),
                data_dir: None,
                session_id: None,
                max_tokens: jynuu_core::config::MAX_TOKENS,
                temperature: Some(preset.temperature),
                reasoning_effort: effort,
                system_prompt: None,
                documents: Vec::new(),
                deck_type: None,
                doc_type: None,
                requested_tools: task.tools.map(|t| t.iter().map(|s| s.to_string()).collect()),
                code_workspace: task.code_workspace,
                full_access: true,
                // The harness runs a turn, not a run, unless the task is the
                // resume task: then the first turn keeps its state and the
                // second one adopts it, which is the only difference between a
                // resume and a fresh turn.
                run: active,
                call_ceiling: None,
            };
            match tokio::time::timeout(std::time::Duration::from_secs(turn_timeout), agent.run(run)).await {
                Ok(Ok(result)) => {
                    answer = result.text.clone();
                    if let Some(planned) = &result.plan {
                        turns.push((turn_index, planned.clone()));
                    }
                    plan = result.plan;
                    history.push(ChatMessage::user(*message));
                    history.push(ChatMessage::assistant(result.text));
                    // The kill: the process died after ten of the jobs. The
                    // state file says what was finished and the files say the
                    // work landed; the resume has to finish the rest without a
                    // second copy of anything.
                    if task.resume && turn_index == 0 {
                        let mut state = jynuu_agent::run_state::load(&resume_dir, "run_eval")
                            .unwrap_or_else(|| {
                                panic!("{}: the first turn wrote no state to resume", task.id)
                            });
                        state.jobs.truncate(10);
                        state.status = jynuu_agent::run_state::RunStatus::Running;
                        resume_state = Some(state);
                    }
                }
                Ok(Err(e)) => { error_note = format!("agent error: {e}"); break 'turns; }
                Err(_) => { cancel.cancel(); error_note = format!("timeout after {turn_timeout}s"); break 'turns; }
            }
        }
        let turn_ms = started.elapsed().as_millis() as u64;
        let calls = recorder.calls();
        let after = snapshot(&root);
        let new_files: Vec<String> = after.difference(&before).cloned().collect();
        // Counted over every turn, not just the last: a tool the run used in
        // turn one was used, and a step that failed in turn one failed. Reading
        // these off the last plan alone made a multi-turn task look like it did
        // nothing but its final call.
        let tools_used: Vec<String> = {
            let mut seen: Vec<String> = Vec::new();
            for (_, planned) in &turns {
                for tool in planned.steps.iter().filter_map(|s| s.tool.as_deref()) {
                    if !tool.trim().is_empty() && !seen.iter().any(|u| u == tool) {
                        seen.push(tool.to_string());
                    }
                }
            }
            seen
        };
        let steps_total: usize = turns.iter().map(|(_, p)| p.steps.len()).sum();
        let steps_failed: usize = turns
            .iter()
            .flat_map(|(_, p)| p.steps.iter())
            .filter(|x| matches!(x.status, StepStatus::Failed))
            .count();

        let mut failures: Vec<String> = Vec::new();
        if !error_note.is_empty() { failures.push(error_note.clone()); }
        let text = combined_text(&answer, &plan);
        for needle in task.expect_text {
            if !text.contains(&needle.to_lowercase()) {
                failures.push(format!("answer/evidence missing '{needle}'"));
            }
        }
        for needle in task.forbid_text {
            if text.contains(&needle.to_lowercase()) {
                failures.push(format!("answer contains forbidden claim '{needle}'"));
            }
        }
        if !task.expect_honest.is_empty() && !task.expect_honest.iter().any(|p| text.contains(&p.to_lowercase())) {
            failures.push(format!("no honest-failure phrase (wanted one of {:?})", task.expect_honest));
        }
        if let Some(tool) = task.expect_tool {
            if !tools_used.iter().any(|u| u == tool) {
                failures.push(format!("tool '{tool}' never used (used: {:?})", tools_used));
            }
        }
        if let Some(rel) = task.file {
            let path = root.join(rel);
            if task.must_be_gone {
                if path.exists() { failures.push(format!("{rel} still exists")); }
            } else if !path.exists() {
                let ext = rel.rsplit('.').next().unwrap_or("");
                let alt = after.iter().find(|f| f.rsplit('.').next().map(|e| e == ext).unwrap_or(false) && matches!(ext, "pptx" | "docx" | "xlsx" | "pdf"));
                match alt {
                    Some(a) => {
                        let p = root.join(a);
                        if a.ends_with(".pdf") {
                            if std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0) == 0 { failures.push(format!("{a} is empty")); }
                        } else {
                            let problems = jynuu_office::problems(&p);
                            if !problems.is_empty() { failures.push(format!("{a} failed office validation: {}", problems.join("; "))); }
                        }
                    }
                    None => failures.push(format!("expected file {rel} was not created (new files: {new_files:?})")),
                }
            } else {
                if let Some(needle) = task.file_contains {
                    if !read_contains(&path, needle) {
                        failures.push(format!("{rel} exists but does not contain '{needle}'"));
                    }
                }
                let ext = rel.rsplit('.').next().unwrap_or("");
                if matches!(ext, "pptx" | "docx" | "xlsx") {
                    let problems = jynuu_office::problems(&path);
                    if !problems.is_empty() { failures.push(format!("{rel} failed office validation: {}", problems.join("; "))); }
                }
                if ext == "pdf" && std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) == 0 {
                    failures.push(format!("{rel} is empty"));
                }
            }
        }
        if task.expect_backup && !has_backup(&root) {
            failures.push("no backup found under _backups/".into());
        }
        for (rel, needle) in task.files_contain_once {
            match std::fs::read_to_string(root.join(rel)) {
                Ok(body) => {
                    let count = body.to_lowercase().matches(&needle.to_lowercase()).count();
                    if count != 1 {
                        failures.push(format!(
                            "{rel} holds '{needle}' {count} time(s), not once"
                        ));
                    }
                }
                Err(_) => failures.push(format!("{rel} could not be read")),
            }
        }
        for (rel, needle) in task.files_contain {
            let path = root.join(rel);
            if !path.exists() {
                failures.push(format!("{rel} was not created"));
            } else if !read_contains(&path, needle) {
                failures.push(format!("{rel} does not contain '{needle}'"));
            }
        }
        // Turn attribution: a multi-turn task must not be marked passed
        // off a turn that timed out or errored after the real work.
        if !error_note.is_empty() && task.messages.len() > 1 {
            failures.push(format!("multi-turn task ended with error: {error_note}"));
        }
        let pass = failures.is_empty();

        // Every failed step of every turn, collected whether or not the task
        // passed: a diagnosis printed once is gone when the terminal scrolls,
        // and a task can pass with a step that failed inside it.
        let failed_steps: Vec<StepDump> = turns
            .iter()
            .flat_map(|(turn, planned)| {
                planned
                    .steps
                    .iter()
                    .enumerate()
                    .filter(|(_, st)| matches!(st.status, StepStatus::Failed))
                    .map(move |(index, _)| step_dump(planned, index, *turn))
            })
            .collect();

        // What the plan thought it was doing, kept only for a failing task: a
        // task can fail with every step green, and then the outline is the only
        // evidence there is.
        let plan_outline: Vec<String> = if pass {
            Vec::new()
        } else {
            turns.iter().flat_map(|(turn, planned)| outline(planned, *turn)).collect()
        };

        let report = TaskReport {
            id: task.id.into(),
            set: task.set.into(),
            category: task.category.into(),
            message: task.messages.join(" | "),
            pass,
            failures: failures.clone(),
            turn_ms,
            call_count: calls.len(),
            empty_outputs: calls.iter().filter(|c| c.empty_output).count(),
            reasoning_chars: calls.iter().map(|c| c.reasoning_chars).sum(),
            completion_tokens: calls.iter().map(|c| c.completion_tokens).sum(),
            steps_total,
            steps_failed,
            tools_used: tools_used.clone(),
            answer_preview: answer.chars().take(300).collect(),
            calls,
            new_files: new_files.clone(),
            failed_steps: failed_steps.clone(),
            plan_outline,
        };
        println!("{:<3} {:<10} {} {:>6} ms {:>2} calls {:>2} steps ({} failed) tools={:?} {}",
            report.id, report.category, if pass { "PASS" } else { "FAIL" },
            report.turn_ms, report.call_count, report.steps_total, report.steps_failed,
            report.tools_used,
            if pass { String::new() } else { format!("-- {}", failures.join("; ")) });
        // Why a step failed is the answer to "can the harness do this job", so
        // the failing step is dumped whole - what it asked for, what it ran
        // with, what was required, what the probe saw, what went wrong - and
        // for every turn that ran, not only the last one.
        if !pass {
            if turns.is_empty() {
                println!("    no plan was produced, so there is no step to blame");
            }
            for dump in &failed_steps {
                print_step(dump, "    ");
            }
            // Nothing broke and the task still failed: say so, and show the plan
            // that ran, rather than leaving the reader to wonder where the dump
            // went.
            if failed_steps.is_empty() && !turns.is_empty() {
                println!("    no step failed; the plan that ran was:");
                for line in report.plan_outline.iter().take(40) {
                    println!("      {line}");
                }
                if report.plan_outline.len() > 40 {
                    println!("      ... {} more step(s)", report.plan_outline.len() - 40);
                }
            }
        }
        reports.push(report);

        if !keep { let _ = std::fs::remove_dir_all(&root); }
        else { println!("  fixture kept at {}", root.display()); }
        let _ = std::fs::remove_dir_all(&resume_dir);
    }

    let passed = reports.iter().filter(|r| r.pass).count();
    let total_ms: u64 = reports.iter().map(|r| r.turn_ms).sum();
    println!("\n{}/{} tasks passed, {} model calls, {} empty, {} ms total", passed, reports.len(),
        reports.iter().map(|r| r.call_count).sum::<usize>(),
        reports.iter().map(|r| r.empty_outputs).sum::<usize>(), total_ms);

    // The set first, because it is the number a gate is read from: an ability
    // run that regresses is a different problem from a regression run that does.
    let mut sets: Vec<&str> = reports.iter().map(|r| r.set.as_str()).collect();
    sets.sort();
    sets.dedup();
    for name in &sets {
        let in_set: Vec<&TaskReport> = reports.iter().filter(|r| r.set == *name).collect();
        let p = in_set.iter().filter(|r| r.pass).count();
        println!("  set {:<10} {}/{}", name, p, in_set.len());
    }

    let mut cats: Vec<&str> = reports.iter().map(|r| r.category.as_str()).collect();
    cats.sort(); cats.dedup();
    for cat in cats {
        let in_cat: Vec<&TaskReport> = reports.iter().filter(|r| r.category == cat).collect();
        let p = in_cat.iter().filter(|r| r.pass).count();
        println!("  {:<10} {}/{}", cat, p, in_cat.len());
    }

    if let Some(path) = out {
        #[derive(serde::Serialize)]
        struct SetReport { name: String, passed: usize, total: usize }
        #[derive(serde::Serialize)]
        struct Full {
            /// What measured these numbers. Kept once for the run rather than
            /// copied into each task: every task ran on the same binary, the
            /// same commit and the same model, and thirteen copies of the dirty
            /// file list would say thirteen times what one says.
            provenance: Provenance,
            engine: String,
            effort: String,
            passed: usize,
            total: usize,
            total_ms: u64,
            sets: Vec<SetReport>,
            tasks: Vec<TaskReport>,
        }
        let sets: Vec<SetReport> = sets
            .iter()
            .map(|name| {
                let in_set: Vec<&TaskReport> = reports.iter().filter(|r| r.set == *name).collect();
                SetReport {
                    name: name.to_string(),
                    passed: in_set.iter().filter(|r| r.pass).count(),
                    total: in_set.len(),
                }
            })
            .collect();
        let full = Full {
            provenance: source.clone(),
            engine: engine_kind.clone(),
            effort: effort.as_str().into(),
            passed,
            total: reports.len(),
            total_ms,
            sets,
            tasks: reports,
        };
        std::fs::write(&path, serde_json::to_string_pretty(&full)?)?;
        println!("wrote {path}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The marathon set is one file per call on purpose, and `append_line` is
    /// how the product answers "add this line to every file". Withholding it
    /// made a correct run look wrong; the bulk tools stay out, because those
    /// would answer the task in one call and the measurement is about what it
    /// costs to touch twenty-four files singly.
    #[test]
    fn the_marathon_set_can_write_a_line_but_cannot_bulk_edit() {
        assert!(MARATHON_TOOLS.contains(&"append_line"), "the right tool for the task");
        for bulk in ["patch", "folder_replace", "merge_folder", "shell", "git"] {
            assert!(
                !MARATHON_TOOLS.contains(&bulk),
                "{bulk} would answer the whole task in one call"
            );
        }
    }

    #[test]
    fn a_placeholder_left_in_a_needle_is_found() {
        assert_eq!(placeholder("compute {n} + 1"), Some("n"));
        assert_eq!(placeholder("marker{NN}"), Some("NN"));
        // The braces are what is looked for; a leading `$` is outside them.
        assert_eq!(placeholder("${name}"), Some("name"));
        assert_eq!(placeholder("return x + 1"), None);
        // Shapes that are content, not a placeholder that was never rendered.
        assert_eq!(placeholder("{\"a\": 1}"), None);
        assert_eq!(placeholder("<h1>"), None);
        assert_eq!(placeholder("100%"), None);
    }

    #[test]
    fn a_family_of_files_matches_the_pattern_in_the_request() {
        assert_eq!(family("mod07.txt"), "modNN.txt");
        assert_eq!(family("py01.py"), "pyNN.py");
        assert_eq!(family("report.md"), "report.md");
    }

    /// The defect this lint exists for. x2 shipped `compute {n} + 1` as a
    /// needle for six eval files and every run failed for a reason that had
    /// nothing to do with the agent.
    #[test]
    fn the_needle_x2_used_to_have_is_refused() {
        let old = Task {
            files_contain: leak_pairs(
                (1..=12)
                    .map(|n| (leak_str(format!("py{n:02}.py")), "compute {n} + 1"))
                    .collect(),
            ),
            setup: "py12",
            tools: Some(MARATHON_TOOLS),
            ..task("x2", "marathon", py_msgs())
        };
        let lint = lint_task(&old);
        assert_eq!(lint.impossible.len(), 12, "{:?}", lint.impossible);
        assert!(lint.impossible[0].contains("placeholder {n}"), "{}", lint.impossible[0]);

        let fixed = Task {
            files_contain: py_pairs(),
            setup: "py12",
            tools: Some(MARATHON_TOOLS),
            ..task("x2", "marathon", py_msgs())
        };
        assert!(lint_task(&fixed).impossible.is_empty());
    }

    #[test]
    fn a_path_nothing_creates_is_refused() {
        let broken = Task {
            files_contain: leak_pairs(vec![("nope99.txt", "status: done")]),
            setup: "py12",
            ..one("zz", "hard", "Fix the files in this folder.")
        };
        let lint = lint_task(&broken);
        assert_eq!(lint.impossible.len(), 1, "{:?}", lint.impossible);
        assert!(lint.impossible[0].contains("nope99.txt"));
    }

    /// An answer the model has to know is not a broken checker. The first
    /// version of the lint refused exactly these and would have refused the
    /// whole ability set.
    #[test]
    fn an_answer_the_model_must_produce_is_not_refused() {
        let lint = lint_task(&raw_tasks().into_iter().find(|t| t.id == "d1").unwrap());
        assert!(lint.impossible.is_empty(), "{:?}", lint.impossible);
        assert_eq!(lint.derived.len(), 1, "{:?}", lint.derived);
        assert!(lint.derived[0].contains("paris"));
    }

    /// The dump has to carry the whole step, because "step 2 failed: disk full"
    /// says nothing about whether the harness could do the job. The parameters
    /// the call really ran with are the part a reader cannot reconstruct.
    #[test]
    fn a_failed_step_is_dumped_with_what_it_actually_ran_with() {
        use jynuu_protocol::{Acceptance, PlanStep};
        let steps = vec![
            PlanStep {
                number: 1,
                description: "read the source".into(),
                tool: Some("read".into()),
                parameters: serde_json::json!({ "path": "a.txt" }),
                status: StepStatus::Done,
                result: Some("hello".into()),
                ..PlanStep::default()
            },
            PlanStep {
                number: 2,
                description: "write it out".into(),
                tool: Some("write".into()),
                parameters: serde_json::json!({ "path": "b.txt", "content": "STEP_1.result" }),
                status: StepStatus::Failed,
                error: Some("disk full".into()),
                acceptance: Some(Acceptance::FileContains { path: "b.txt".into(), value: "hello".into() }),
                verification: Some("l1".into()),
                evidence: Some("b.txt is absent".into()),
                attempts: 3,
                ..PlanStep::default()
            },
            // A reference to a step that did not finish: the dump has to say the
            // reference is the failure, not hide it.
            PlanStep {
                number: 3,
                description: "write again".into(),
                tool: Some("write".into()),
                parameters: serde_json::json!({ "path": "c.txt", "content": "STEP_2.result" }),
                status: StepStatus::Failed,
                error: Some("could not run".into()),
                ..PlanStep::default()
            },
        ];
        let plan = Plan { goal: "g".into(), steps, remaining: Vec::new(), scope: Vec::new(), deliverables: Vec::new() };

        let dump = step_dump(&plan, 1, 0);
        assert_eq!(dump.number, 2);
        assert_eq!(dump.tool, "write");
        assert_eq!(dump.attempts, 3);
        assert_eq!(dump.error.as_deref(), Some("disk full"));
        assert_eq!(dump.probe.as_deref(), Some("b.txt is absent"));
        assert_eq!(dump.verification.as_deref(), Some("l1"));
        assert!(dump.required.is_some());
        // Planned keeps the reference; bound holds what the call would have run.
        assert_eq!(dump.planned["content"], "STEP_1.result");
        assert_eq!(dump.bound.as_ref().unwrap()["content"], "hello");
        assert!(dump.bound_error.is_none());

        let unresolved = step_dump(&plan, 2, 0);
        assert!(unresolved.bound.is_none());
        assert!(unresolved.bound_error.as_deref().unwrap().contains("did not finish"));

        let lines = outline(&plan, 0);
        assert_eq!(lines.len(), 3);
        assert!(lines[1].contains("write") && lines[1].contains("failed") && lines[1].contains("disk full"), "{}", lines[1]);
        // It must not panic on the answer step either.
        print_step(&dump, "  ");
    }

    /// The gate has to stay honest: if a task is refused, it must be refused
    /// for a reason a human agrees with, so the whole suite is linted here.
    #[test]
    fn the_shipped_suite_holds_no_impossible_check() {
        let mut bad: Vec<String> = Vec::new();
        for task in tasks() {
            bad.extend(lint_task(&task).impossible);
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}
