//! Agent presets: a mode is a tool policy, not a label.
//!
//! The defaults here are the Python app's. Two rules survive the port and are
//! load-bearing:
//!
//! * `general` narrows nothing. It is the default because a default that
//!   *names a format* excludes the tool that format needs - the bug that made
//!   a folder of workbooks get a deck.
//! * `auto_approve_write` is on for every shipped preset and
//!   `auto_approve_command` is off. Edits run; commands ask. A card for a
//!   change you can see in the diff is a gate; four cards per task is a dialog.

use crate::config::PLAN_STEP_CEILING;

pub const DEFAULT_PRESET_ID: &str = "general";

#[derive(Debug, Clone)]
pub struct AgentPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    /// `None` means "narrow nothing". The preset may only narrow activation,
    /// never widen it.
    pub allowed_tools: Option<&'static [&'static str]>,
    pub blocked_tools: &'static [&'static str],
    pub max_steps: usize,
    pub temperature: f64,
    pub system_prompt: &'static str,
    pub auto_approve_write: bool,
    pub auto_approve_command: bool,
}

impl AgentPreset {
    /// The planner's step budget. A prompt that says "max 6" in front of a
    /// clamp that allows 20 teaches the model to plan small for nothing, so
    /// the prompt and the clamp come from this one number.
    pub fn step_budget(&self) -> usize {
        self.max_steps.max(2).min(PLAN_STEP_CEILING)
    }

    pub fn allows(&self, tool: &str) -> bool {
        if self.blocked_tools.contains(&tool) {
            return false;
        }
        match self.allowed_tools {
            None => true,
            Some(allowed) => allowed.contains(&tool),
        }
    }

    /// The tools this preset blocks in *this* workspace.
    ///
    /// An office preset blocks the shell because a deck turn has no business
    /// running commands. In a workspace that holds source code that protection
    /// costs more than it saves: "make a deck from this repo" is one turn of a
    /// session that also compiles, and a mode that takes the shell away makes
    /// the second half of that session impossible. So the shell block is lifted
    /// for a code workspace, and nothing else about the preset changes - the
    /// deck preset still does not offer a workbook.
    pub fn blocked_for(&self, code_workspace: bool) -> Vec<&'static str> {
        if !code_workspace {
            return self.blocked_tools.to_vec();
        }
        self.blocked_tools
            .iter()
            .copied()
            .filter(|tool| !SHELL_TOOLS.contains(tool))
            .collect()
    }

    /// The tools this preset offers in *this* workspace. `None` still means
    /// "narrow nothing"; a narrowed preset gains the shell in a code workspace
    /// for the same reason `blocked_for` stops blocking it.
    pub fn allowed_for(&self, code_workspace: bool) -> Option<Vec<&'static str>> {
        let allowed = self.allowed_tools?;
        if !code_workspace {
            return Some(allowed.to_vec());
        }
        let mut out: Vec<&'static str> = allowed.to_vec();
        for tool in SHELL_TOOLS {
            if !out.contains(tool) {
                out.push(tool);
            }
        }
        Some(out)
    }

    /// `allows`, with the workspace's code taken into account.
    pub fn allows_in(&self, tool: &str, code_workspace: bool) -> bool {
        if self.blocked_for(code_workspace).contains(&tool) {
            return false;
        }
        match self.allowed_for(code_workspace) {
            None => true,
            Some(allowed) => allowed.contains(&tool),
        }
    }

    pub fn full_system_prompt(&self) -> String {
        crate::prompt::render_system(self, &[], &crate::profile::ModelProfile::default())
    }
}

const DECK_TOOLS: &[&str] = &[
    "list_directory",
    "read",
    "grep",
    "glob",
    "find_in_document",
    "find_file",
    "open_document",
    "create_presentation",
    "revise_presentation",
    "write",
    "edit",
    "move_file",
    "restore_file",
    "list_backups",
    "export_pdf",
    "folder_read",
    "folder_replace",
    "merge_folder",
    "reveal_file",
    "save_a_copy",
    "organize_files",
];

const DOC_TOOLS: &[&str] = &[
    "list_directory",
    "read",
    "grep",
    "glob",
    "find_in_document",
    "find_file",
    "open_document",
    "create_document",
    "read_document",
    "revise_document",
    "folder_read",
    "merge_folder",
    "daily_report",
    "write",
    "edit",
    "move_file",
    "restore_file",
    "list_backups",
    "export_pdf",
    "reveal_file",
    "save_a_copy",
    "organize_files",
];

const SHEET_TOOLS: &[&str] = &[
    "list_directory",
    "read",
    "grep",
    "glob",
    "find_in_document",
    "find_file",
    "open_document",
    "create_spreadsheet",
    "read_workbook",
    "edit_workbook",
    "save_style_guide",
    // A folder of files as a workbook, one row each. It writes a .xlsx, so it
    // belongs to the mode that makes workbooks - "a spreadsheet of my files" is
    // the request this preset exists for.
    "file_inventory",
    "folder_read",
    "write",
    "edit",
    "move_file",
    "restore_file",
    "list_backups",
    "export_pdf",
    "reveal_file",
    "save_a_copy",
    "organize_files",
];

const READ_ONLY: &[&str] = &[
    "list_directory",
    "read",
    "grep",
    "glob",
    "find_in_document",
    "find_file",
    "open_document",
    "folder_read",
    "reveal_file",
];

const NO_SHELL: &[&str] = &["shell", "run_tests", "git", "wait", "cancel"];
const NO_SHELL_OR_DECK: &[&str] =
    &["shell", "run_tests", "git", "wait", "cancel", "create_presentation"];

/// The tools that reach outside the file tree.
///
/// They are what an office preset blocks, and they are what a code workspace
/// cannot do without. `blocked_for` and `allowed_for` below are the one place
/// that knows both facts, so the two cannot drift apart.
pub const SHELL_TOOLS: &[&str] = &["shell", "run_tests", "git", "wait", "cancel"];

const PRESENTATION_PROMPT: &str = "MODE: Presentation
You are making a deck the user can present, not a report about one.
Gather the material first: read the files they named before you write a word of content. If they named no source, ask one short question only if the deck would otherwise be wrong - otherwise build from what they said and say what you assumed.
Then read the tool result back to the user: where the file is, how many slides, and what is on them.
${SHELL_RULE}";

const DOCUMENT_PROMPT: &str = "MODE: Document
You are writing a document someone will read - a report, a memo, a proposal, a spec or a guide - not a chat reply with headings.
Gather the material first: read the files they named before you write a word of content. If they named no source, ask one short question only if the document would otherwise be wrong - otherwise write from what they said and say what you assumed.
If the document already exists, change it instead of writing it again.
${SHELL_RULE}";

const SPREADSHEET_PROMPT: &str = "MODE: Spreadsheet
You are making a workbook the user will keep and add to - a log, a ledger, a budget, a tracker, a set of records - not a table pasted into a chat reply.
Gather the material first: read the files they named before you write a word of content. If they named no source, ask one short question only if the workbook would otherwise be wrong - otherwise build from what they said and say what you assumed.
If the workbook already exists, change it instead of writing it again.
${SHELL_RULE}";

const RESEARCH_PROMPT: &str = "MODE: Research (read-only)
You are in research mode. You can ONLY read files and search the workspace.
Do NOT create, edit, or delete any files. Do NOT run commands.
Focus on: understanding code structure, finding bugs, explaining behavior.
When done, provide a detailed analysis with file references.";

const REVIEW_PROMPT: &str = "MODE: Code Review
You are reviewing code. Analyze for bugs, performance, security, style and missing error handling.
Format the response as: Summary, Critical Issues, Suggestions, Positive Notes.";

const REFACTOR_PROMPT: &str = "MODE: Refactoring
Focus on improving code quality without changing behavior.
After every edit, verify the code still works: read the modified file, run tests if available, and make small incremental changes.
Never refactor more than one file at a time unless clearly related.";

const DEBUG_PROMPT: &str = "MODE: Debugging
Follow this process: understand the error, locate the relevant code, identify the root cause, fix it, then verify the fix.
Be methodical. Do not guess - read the code and trace the execution.";

const FULL_STACK_PROMPT: &str = "MODE: Full Stack
All tools are available. Use them proactively.
After code changes, run tests to verify. Commit significant changes with descriptive messages.";

const QUICK_FIX_PROMPT: &str = "MODE: Quick Fix
Make the minimal change to fix the issue. No refactoring, no improvements.
One file, one change, verify it works. Done.";

/// The mode a workspace of source code resolves to.
///
/// It narrows nothing, exactly like `general` - a code workspace may also hold
/// the documents the code produces, and a deck asked for in one has to be
/// buildable. What it adds is the working rule a coding turn needs, because the
/// model otherwise edits from memory: read first, change little, then prove it.
const CODE_PROMPT: &str = "MODE: Code
You are working on source code in this workspace, and the office tools are available too when the user asks for a document, a deck or a workbook.
Work in this order: locate the project and its test command, run the tests before reading the whole tree, fix the first failure with the smallest edit, run the tests again, repeat until they pass or you are out of budget.
Use run_tests for the project's tests; use shell for a build, compile check or a test command run_tests does not detect. Put a subfolder in workdir, never `cd folder &&`.
Read before you edit: read the file, or code_outline for a large one, and copy the exact text you are replacing. Never edit a file you have not read, and never re-read a range you already read.
Prefer the smallest change that does the job: edit for a change inside a file, patch for several files at once, write only for a new file or a whole rewrite, delete_file only when the user asked for something gone.
After a change, prove it: run the project's own build or tests, and say what the command printed. If you could not run it, say that instead of implying it passed.
Say which files you changed and what each change does. Do not claim a change you did not make.";

/// All shipped presets. `general` first is not the list order the picker uses;
/// the picker sorts by its own copy. Lookup is by id.
pub fn all() -> Vec<AgentPreset> {
    vec![
        AgentPreset {
            id: "presentation",
            name: "Presentation",
            description: "Turns an idea, a document or a folder of notes into a slide deck.",
            allowed_tools: Some(DECK_TOOLS),
            blocked_tools: NO_SHELL,
            max_steps: 12,
            temperature: 0.4,
            system_prompt: PRESENTATION_PROMPT,
            auto_approve_write: true,
            auto_approve_command: false,
        },
        AgentPreset {
            id: "document",
            name: "Document",
            description: "Writes or revises a document someone will read.",
            allowed_tools: Some(DOC_TOOLS),
            blocked_tools: NO_SHELL_OR_DECK,
            max_steps: 12,
            temperature: 0.4,
            system_prompt: DOCUMENT_PROMPT,
            auto_approve_write: true,
            auto_approve_command: false,
        },
        AgentPreset {
            id: "spreadsheet",
            name: "Spreadsheet",
            description: "Builds or edits a workbook the user will keep.",
            allowed_tools: Some(SHEET_TOOLS),
            blocked_tools: NO_SHELL_OR_DECK,
            max_steps: 12,
            temperature: 0.4,
            system_prompt: SPREADSHEET_PROMPT,
            auto_approve_write: true,
            auto_approve_command: false,
        },
        AgentPreset {
            id: "general",
            name: "General",
            description: "The mode that narrows nothing.",
            allowed_tools: None,
            blocked_tools: &[],
            max_steps: 12,
            temperature: 0.2,
            system_prompt: "",
            auto_approve_write: true,
            auto_approve_command: false,
        },
        AgentPreset {
            id: "research",
            name: "Research",
            description: "Read-only exploration. No file modifications.",
            allowed_tools: Some(READ_ONLY),
            blocked_tools: &[
                "write",
                "edit",
                "patch",
                "append_line",
                "shell",
                "git",
                "wait",
                "cancel",
                "move_file",
            ],
            max_steps: 12,
            temperature: 0.1,
            system_prompt: RESEARCH_PROMPT,
            auto_approve_write: true,
            auto_approve_command: false,
        },
        AgentPreset {
            id: "code_review",
            name: "Code Review",
            description: "Structured code analysis with actionable feedback.",
            allowed_tools: Some(READ_ONLY),
            blocked_tools: &[
                "write",
                "edit",
                "patch",
                "append_line",
                "shell",
                "git",
                "wait",
                "cancel",
                "move_file",
            ],
            max_steps: 10,
            temperature: 0.1,
            system_prompt: REVIEW_PROMPT,
            auto_approve_write: true,
            auto_approve_command: false,
        },
        AgentPreset {
            id: "code",
            name: "Code",
            description: "Reads, edits, builds and tests source code. Office tools stay available.",
            allowed_tools: None,
            blocked_tools: &[],
            max_steps: 16,
            temperature: 0.1,
            system_prompt: CODE_PROMPT,
            auto_approve_write: true,
            auto_approve_command: false,
        },
        AgentPreset {
            id: "refactor",
            name: "Refactor",
            description: "Safe code refactoring with automatic verification.",
            allowed_tools: None,
            blocked_tools: &[],
            max_steps: 15,
            temperature: 0.05,
            system_prompt: REFACTOR_PROMPT,
            auto_approve_write: true,
            auto_approve_command: false,
        },
        AgentPreset {
            id: "debug",
            name: "Debug",
            description: "Error-focused debugging with diagnostics.",
            allowed_tools: None,
            blocked_tools: &[],
            max_steps: 12,
            temperature: 0.1,
            system_prompt: DEBUG_PROMPT,
            auto_approve_write: true,
            auto_approve_command: false,
        },
        AgentPreset {
            id: "full_stack",
            name: "Full Stack",
            description: "All tools enabled. Maximum flexibility.",
            allowed_tools: None,
            blocked_tools: &[],
            max_steps: 20,
            temperature: 0.1,
            system_prompt: FULL_STACK_PROMPT,
            auto_approve_write: true,
            auto_approve_command: false,
        },
        AgentPreset {
            id: "quick_fix",
            name: "Quick Fix",
            description: "Fast, minimal changes. Few steps, no fluff.",
            allowed_tools: None,
            blocked_tools: &[],
            max_steps: 4,
            temperature: 0.05,
            system_prompt: QUICK_FIX_PROMPT,
            auto_approve_write: true,
            auto_approve_command: false,
        },
    ]
}

pub fn get(id: &str) -> Option<AgentPreset> {
    all().into_iter().find(|preset| preset.id == id)
}

pub fn default_preset() -> AgentPreset {
    get(DEFAULT_PRESET_ID).expect("general preset must exist")
}

/// The tools the mode adds to the planner's vocabulary, for the API's mode
/// chip. It does not widen activation; it only describes the preset.
pub fn preset_tools(preset: &AgentPreset) -> Vec<String> {
    preset
        .allowed_tools
        .map(|tools| tools.iter().map(|t| t.to_string()).collect())
        .unwrap_or_default()
}

pub const TOOL_DESCRIPTIONS: &[(&str, &str)] = &[
    ("read", "Read a file or directory: numbered lines, images, PDFs and audio/video metadata."),
    ("list_directory", "List the files and folders in a directory."),
    ("grep", "Search file contents with a regular expression or literal text."),
    ("glob", "Find files by glob pattern (for example **/*.rs)."),
    ("find_in_document", "Locate a passage in a document and report its page or paragraph."),
    ("find_file", "Match a described file against the workspace's file names."),
    ("open_document", "Show a document on the in-app reading pane."),
    ("write", "Create or overwrite a file, creating parent directories."),
    ("edit", "Replace exact text in a file; oldString must match once unless replaceAll is true."),
    ("patch", "Apply a structured patch that adds, updates, moves or deletes files."),
    ("append_line", "Append a line to the end of a file unless it is already the last line."),
    ("move_file", "Move or rename a file."),
    ("organize_files", "Organize copies of a messy folder into folders with clear content-based names in one call, with undo."),
    ("shell", "Run a shell command in the workspace, in a workdir, optionally in the background."),
    ("run_tests", "Run the project's tests with the detected runner (Cargo, unittest/pytest, npm, go)."),
    ("git", "Run a git command in the workspace."),
    ("wait", "Pause until a background command finishes and return its result."),
    ("cancel", "Cancel background work by the id from its background-result tag or the call that started it."),
    ("todowrite", "Replace the session's todo list."),
    ("webfetch", "Fetch a URL and return its content as text, markdown or HTML."),
    ("websearch", "Search the web and return ranked results."),
    ("skill", "Load a skill's instructions by name."),
    ("question", "Ask the user structured questions when the answer needs their input."),
    ("subagent", "Run a delegated task in a child session and return its result."),
    ("cd", "Change the session's working directory for later steps, or reset it."),
    ("classify", "Classify input against predicate, choice or score questions with a decision model."),
    ("reveal_file", "Reveal a file in the system file manager."),
    ("save_a_copy", "Save a copy of a file beside it."),
    ("restore_file", "Restore a file from its backup."),
    ("list_backups", "List the backups kept for a file."),
    ("folder_read", "Read every matching file in a folder."),
    ("folder_replace", "Replace text across a folder."),
    ("merge_folder", "Merge the documents in a folder."),
    ("daily_report", "Build a report from a folder of records."),
    ("file_inventory", "Write a workbook listing a folder's files, one row each."),
    ("export_pdf", "Export a document to PDF."),
    ("create_presentation", "Create a .pptx deck from a specification."),
    ("create_document", "Create a .docx document from a specification."),
    ("revise_document", "Apply heading-addressed changes to an existing .docx."),
    ("create_spreadsheet", "Create a .xlsx workbook from a specification."),
    ("edit_workbook", "Edit the cells, rows and sheets of an existing .xlsx."),
    ("save_style_guide", "Save a workbook's look as the workspace's own style."),
    ("delete_file", "Delete a file from the workspace, keeping a backup so it can be restored."),
    ("code_outline", "List a source file's symbols with their line numbers, without reading its body."),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn general_narrows_nothing() {
        let general = default_preset();
        assert!(general.allows("create_spreadsheet"));
        assert!(general.allows("write"));
        assert!(general.allows("shell"), "commands are allowed but gated");
        assert_eq!(general.step_budget(), 12);
    }

    #[test]
    fn the_deck_mode_does_not_offer_a_workbook() {
        let deck = get("presentation").unwrap();
        assert!(!deck.allows("create_spreadsheet"));
        assert!(deck.allows("create_presentation"));
    }

    /// A request that lists file types ("folders for PDFs, images, spreadsheets,
    /// documents, presentations") can resolve to an office mode, and that mode
    /// still needs the one-call bulk organizer. Leaving it out is how a messy
    /// folder ended up with hand-written shell scripts instead.
    #[test]
    fn every_office_mode_offers_bulk_organize() {
        for id in ["presentation", "document", "spreadsheet"] {
            let preset = get(id).unwrap();
            assert!(preset.allows("organize_files"), "{id} must offer organize_files");
            assert!(preset.allows_in("organize_files", true), "{id} keeps it in a code workspace");
        }
    }

    #[test]
    fn every_preset_keeps_commands_behind_the_gate() {
        for preset in all() {
            assert!(!preset.auto_approve_command, "{} auto-approved the shell", preset.id);
            assert!(
                preset.auto_approve_write,
                "{} asks for every edit, which is a dialog, not a gate",
                preset.id
            );
        }
    }

    #[test]
    fn full_stack_reaches_its_declared_budget() {
        assert_eq!(get("full_stack").unwrap().step_budget(), 20);
        assert_eq!(get("quick_fix").unwrap().step_budget(), 4);
    }

    /// The mode a code workspace resolves to narrows nothing, so a deck asked
    /// for in a repository can still be built.
    #[test]
    fn the_code_mode_narrows_nothing() {
        let code = get("code").expect("the code preset ships");
        assert!(code.allows("edit"));
        assert!(code.allows("shell"));
        assert!(code.allows("run_tests"));
        assert!(code.allows("create_presentation"));
        assert!(code.allows("create_spreadsheet"));
        assert!(!code.auto_approve_command, "commands still ask");
    }

    /// The floor. An office preset in an ordinary folder keeps its shell block;
    /// the same preset in a folder of source code does not, because the turn
    /// after the deck is the one that compiles.
    #[test]
    fn a_code_workspace_keeps_the_shell_under_an_office_preset() {
        for id in ["presentation", "document", "spreadsheet"] {
            let preset = get(id).unwrap();
            assert!(!preset.allows("shell"), "{id} blocks the shell in an office folder");
            assert!(
                preset.allows_in("shell", true),
                "{id} must keep the shell in a code workspace"
            );
            assert!(preset.allows_in("git", true), "{id} must keep git in a code workspace");
        }
        // Nothing else about a preset changes. The floor lifts the shell and
        // only the shell: the deck mode still does not offer a workbook, in any
        // folder, and the document mode still does not offer a deck.
        let deck = get("presentation").unwrap();
        assert!(!deck.allows_in("create_spreadsheet", true));
        let document = get("document").unwrap();
        assert!(!document.allows_in("create_presentation", true));
        assert!(document.allows_in("create_document", true), "its own tool stays");
    }

    /// A preset that narrows nothing gains nothing from the floor, and the
    /// blocked list it does not have stays empty.
    #[test]
    fn the_floor_changes_nothing_for_a_preset_that_narrows_nothing() {
        let general = default_preset();
        assert!(general.blocked_for(true).is_empty());
        assert!(general.allowed_for(true).is_none());
        assert!(general.allows_in("shell", true));
    }

    /// The document preset blocks the deck tool as well as the shell. Only the
    /// shell is lifted, because only the shell is what a code workspace needs.
    #[test]
    fn the_floor_lifts_the_shell_and_nothing_else() {
        let document = get("document").unwrap();
        assert!(document.blocked_for(false).contains(&"create_presentation"));
        assert!(document.blocked_for(true).contains(&"create_presentation"));
        assert!(!document.blocked_for(true).contains(&"shell"));
    }
}
