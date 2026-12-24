//! The tool registry: what is registered, what is switched on, and the gate.
//!
//! A tool ships only if all four gates let it through, and every one of them
//! has silently dropped one in the Python app's history:
//!
//! 1. registered in the registry,
//! 2. listed in the catalog (so the settings panel can show it),
//! 3. active in a fresh workspace,
//! 4. allowed by the preset the run uses.
//!
//! This module owns (1) and (3). `presets.rs` owns (4). `catalog()` is (2), and
//! it reports `available: false` for a tool this build has not implemented
//! instead of handing the model a name that will fail at execution time.

use super::tools;
use super::tools::{Tool, ToolContext, ToolError, ToolOutput};
use super::ApprovalGate;
use jynuu_core::config::ReasoningEffort;
use jynuu_protocol::ToolInfo;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const TOOLS_CONFIG_FILE: &str = ".jynuu-tools.json";
/// 17: the OpenCode tool ports take over from the overlapping legacy tools:
/// `read`, `write`, `edit`, `glob`, `grep`, `patch`, `shell`, `wait`, `cancel`
/// and the rest of `opencode::tools()` replace `read_file`, `write_file`,
/// `edit_file`, `edit_files`, `search_files` and `run_command`. A workspace
/// whose activation file predates the switchover gets the ported tools without
/// being re-picked by hand. 18 adds `organize_files`, the one-call bulk sort
/// and rename tool for messy folders.
pub const TOOLS_DEFAULTS_VERSION: u32 = 18;

/// Legacy tools the OpenCode ports replace. They stay implemented in their
/// modules, but the registry no longer ships them: the ported tool is the one
/// implementation the model sees.
pub const RETIRED_TOOLS: &[&str] = &[
    "read_file",
    "write_file",
    "edit_file",
    "edit_files",
    "search_files",
    "run_command",
];

/// The reading tools. Forced on: the app is useless without them, and they
/// change nothing.
pub const DEFAULT_ACTIVE_TOOLS: &[&str] = &[
    "read",
    "list_directory",
    "grep",
    "glob",
    "find_in_document",
    "find_file",
    "open_document",
];

/// The tools that act. On in a fresh workspace, switchable off per workspace.
pub const ON_BY_DEFAULT_TOOLS: &[&str] = &[
    // the six on the code
    "write",
    "edit",
    "append_line",
    "move_file",
    "organize_files",
    "shell",
    "run_tests",
    "git",
    "wait",
    "cancel",
    // the three a coding turn needs: remove a file, change several at once,
    // and see a source file's shape without reading its body
    "delete_file",
    "patch",
    "code_outline",
    // the OpenCode tools that act beyond the file tree
    "todowrite",
    "webfetch",
    "websearch",
    "skill",
    "question",
    "subagent",
    "cd",
    "classify",
    // the four that read and change a folder
    "folder_read",
    "folder_replace",
    "merge_folder",
    "daily_report",
    // the folder's files as a workbook, one row each
    "file_inventory",
    // the convenience and undo path
    "reveal_file",
    "save_a_copy",
    "export_pdf",
    "restore_file",
    "list_backups",
    // the six that make or change Office files, and the two that read them
    // back as structure
    "create_presentation",
    "revise_presentation",
    "create_document",
    "read_document",
    "read_workbook",
    "revise_document",
    "create_spreadsheet",
    "edit_workbook",
    "save_style_guide",
];

/// Tools the catalog knows about but this build does not implement. They are
/// reported as unavailable, never handed to the model: a planner that chooses
/// one wastes the whole turn.
pub const UNPORTED_TOOLS: &[&str] = &[];

/// Tools that were added after a version of the activation file was written.
/// A version-8 file already records the user's decision about everything in
/// `ON_BY_DEFAULT_TOOLS`, so nothing is added on the next bump unless it
/// genuinely shipped since.
pub const TOOLS_NEW_SINCE_V2: &[&str] = &[
    "read_document",
    "read_workbook",
    "revise_document",
    "revise_presentation",
    "edit_workbook",
    "save_style_guide",
    "folder_read",
    "folder_replace",
    "merge_folder",
    "daily_report",
    "file_inventory",
    "delete_file",
    "patch",
    "code_outline",
    "append_line",
    "wait",
    "cancel",
    "run_tests",
    "read",
    "write",
    "edit",
    "grep",
    "shell",
    "todowrite",
    "webfetch",
    "websearch",
    "skill",
    "question",
    "subagent",
    "cd",
    "classify",
];

/// A registry is cloned into a run so the run owns its activation set and
/// handed-over documents. The tools themselves are `Arc`s, so a clone is cheap.
#[derive(Clone)]
pub struct ToolRegistry {    tools: BTreeMap<String, Arc<dyn Tool>>,
    active: HashSet<String>,
    transport: Option<Arc<crate::transport::Transport>>,
    workspace: PathBuf,
    /// Documents the user named this turn. Refreshed by the run, because a
    /// registry outlives a turn.
    handed_over: Vec<PathBuf>,
    focused_document: Option<PathBuf>,
    model: Option<Arc<dyn jynuu_llm::InferenceEngine>>,
    /// The turn's thinking level, handed to any tool that calls the model.
    reasoning_effort: ReasoningEffort,
    /// The background command registry. Shared across turns and with the API
    /// layer, which resumes a session when a job settles.
    background: Arc<super::background::BackgroundCommands>,
    /// The conversation the current turn belongs to.
    session_id: Option<String>,
}

impl ToolRegistry {
    pub fn new(workspace: impl Into<PathBuf>) -> Self {
        let mut tools: BTreeMap<String, Arc<dyn Tool>> = BTreeMap::new();
        // The OpenCode ports are the shipped tools. A legacy tool whose name
        // they took over (`glob`, `wait`, `cancel`) is skipped because the
        // name is already registered; one they replaced under a new name
        // (`read_file`, ...) is skipped by `RETIRED_TOOLS`.
        for tool in tools::opencode::tools()
            .into_iter()
            .chain(tools::files::default_tools())
            .chain(tools::files::acting_tools())
            .chain(tools::code::tools())
            .chain(tools::shell::tools())
            .chain(tools::testing::tools())
            .chain(tools::office::tools())
            .chain(tools::folders::tools())
            .chain(tools::organize::tools())
        {
            let name = tool.name();
            if RETIRED_TOOLS.contains(&name) || tools.contains_key(name) {
                continue;
            }
            tools.insert(name.to_string(), Arc::from(tool));
        }
        let workspace = workspace.into();
        let active = load_active(&workspace, &tools);
        Self {
            tools,
            active,
            transport: None,
            workspace,
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: ReasoningEffort::default(),
            background: super::background::BackgroundCommands::new(),
            session_id: None,
        }
    }

    /// Share the process-wide background command registry with this registry.
    pub fn with_background(
        mut self,
        background: Arc<super::background::BackgroundCommands>,
    ) -> Self {
        self.background = background;
        self
    }

    pub fn set_background(&mut self, background: Arc<super::background::BackgroundCommands>) {
        self.background = background;
    }

    pub fn background(&self) -> Arc<super::background::BackgroundCommands> {
        self.background.clone()
    }

    /// The conversation this turn belongs to, so `wait` and `cancel` only see
    /// the background commands it started.
    pub fn set_session_id(&mut self, session_id: Option<String>) {
        self.session_id = session_id;
    }

    pub fn workspace(&self) -> &Path {
        &self.workspace
    }

    pub fn set_workspace(&mut self, workspace: impl Into<PathBuf>) {
        self.workspace = workspace.into();
        self.active = load_active(&self.workspace, &self.tools);
    }

    pub fn set_model(&mut self, model: Option<Arc<dyn jynuu_llm::InferenceEngine>>) {
        self.model = model;
    }

    /// Give tools a live channel to the turn's window for step-by-step progress.
    pub fn set_transport(&mut self, transport: Option<Arc<crate::transport::Transport>>) {
        self.transport = transport;
    }

    /// The thinking level a tool's own model call should use. Set per turn, so
    /// a tool cannot quietly override what the user chose.
    pub fn set_reasoning_effort(&mut self, effort: ReasoningEffort) {
        self.reasoning_effort = effort;
    }

    pub fn set_handed_over(&mut self, documents: Vec<PathBuf>) {
        self.handed_over = documents;
    }

    /// The document open in the reading pane, if any. It is also handed over,
    /// so "this document" reaches the same file the pane is showing.
    pub fn set_focused_document(&mut self, document: Option<PathBuf>) {
        self.focused_document = document;
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    pub fn is_active(&self, name: &str) -> bool {
        self.active.contains(name)
    }

    pub fn active_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.active.iter().cloned().collect();
        names.sort();
        names
    }

    /// The names a run may actually use: active here, and allowed by the
    /// preset. The preset may only narrow.
    pub fn resolve_active_tools(
        &self,
        requested: Option<&[String]>,
        allowed: Option<&[&str]>,
        blocked: &[&str],
    ) -> Vec<String> {
        let requested_set: Option<HashSet<&str>> = requested.map(|list| {
            list.iter()
                .map(|name| name.as_str())
                .chain(DEFAULT_ACTIVE_TOOLS.iter().copied())
                .collect()
        });
        let mut names: Vec<String> = self
            .tools
            .keys()
            .filter(|name| {
                let in_workspace = self.active.contains(*name)
                    || DEFAULT_ACTIVE_TOOLS.contains(&name.as_str());
                let wanted = requested_set
                    .as_ref()
                    .map(|set| set.contains(name.as_str()))
                    .unwrap_or(true);
                let policy = !blocked.contains(&name.as_str())
                    && allowed.map(|list| list.contains(&name.as_str())).unwrap_or(true);
                in_workspace && wanted && policy
            })
            .cloned()
            .collect();
        names.sort();
        names
    }

    /// Apply the activation list the UI showed, and record it for this
    /// workspace. The reading tools stay on: they change nothing, and without
    /// them the agent cannot read the files it was asked about.
    pub fn apply_requested(&mut self, names: &[String]) {
        let mut next: HashSet<String> =
            DEFAULT_ACTIVE_TOOLS.iter().map(|name| (*name).to_string()).collect();
        for name in names {
            if self.tools.contains_key(name) {
                next.insert(name.clone());
            }
        }
        self.active = next;
        save_active(&self.workspace, &self.active);
    }

    /// Turn a tool on or off for this workspace. A forced-on read cannot be
    /// switched off: the setting would make the agent unable to read the files
    /// it was asked about.
    pub fn set_active(&mut self, name: &str, active: bool) -> std::result::Result<(), String> {
        if !self.tools.contains_key(name) {
            return Err(format!("unknown tool: {name}"));
        }
        if DEFAULT_ACTIVE_TOOLS.contains(&name) {
            return Err(format!("{name} is always on: it is a read, and the agent needs it"));
        }
        if active {
            self.active.insert(name.to_string());
        } else {
            self.active.remove(name);
        }
        save_active(&self.workspace, &self.active);
        Ok(())
    }

    /// Execute a call, honouring the approval gate. `auto_approve` is the
    /// preset's decision; the gate is asked only when it is false and the tool
    /// says this call needs approval.
    pub async fn execute(
        &self,
        name: &str,
        args: Value,
        call_id: &str,
        auto_approve: bool,
        gate: &dyn ApprovalGate,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> std::result::Result<ToolOutput, ToolError> {
        let tool = self.tools.get(name).ok_or_else(|| {
            ToolError::Message(format!(
                "{}: {name}",
                super::UNAVAILABLE_TOOL_MARKER
            ))
        })?;
        if !self.active.contains(name) && !DEFAULT_ACTIVE_TOOLS.contains(&name) {
            return Err(ToolError::Message(format!(
                "{name} is switched off in this workspace. Turn it on in Settings -> Tools."
            )));
        }
        let ctx = ToolContext {
            workspace: self.session_workspace(),
            handed_over: self.handed_over.clone(),
            focused_document: self.focused_document.clone(),
            model: self.model.clone(),
            reasoning_effort: self.reasoning_effort,
            background: self.background.clone(),
            session_id: self.session_id.clone(),
            cancel: cancel.clone(),
            transport: self.transport.clone(),
        };
        let mut args = args;
        if tool.requires_approval(&args)
            && !auto_approve
            && !allowlisted_without_approval(name, &args)
        {
            // The preview is prepared before the card is shown, so a call whose
            // real effect takes analysis (bulk organize: inspect, name, plan)
            // presents exactly what it will do. Nothing is changed here.
            let preview = tool.prepare(&ctx, &args).await;
            let reply = gate
                .request_with(super::ApprovalRequest {
                    id: format!("apr_{}", uuid::Uuid::new_v4().simple()),
                    call_id: call_id.to_string(),
                    tool: name.to_string(),
                    args: args.clone(),
                    preview,
                    description: Some(describe(name, &args)),
                })
                .await;
            if !reply.allowed {
                return Err(ToolError::Denied);
            }
            if !reply.edits.is_empty() {
                // Per-row edits from the card travel with the call: the tool
                // that owns the editable plan applies them to the plan it just
                // prepared. No other tool reads this key.
                args["edits"] = serde_json::json!(reply.edits);
            }
        }
        if cancel.is_cancelled() {
            return Err(ToolError::Cancelled);
        }
        tool.execute(&ctx, args).await
    }

    /// The folder this session's relative paths resolve against. `cd` moves it
    /// for the steps after it; a directory outside the workspace is ignored,
    /// so a session cannot `cd` its way out of the sandbox.
    fn session_workspace(&self) -> PathBuf {
        let Some(cwd) = tools::opencode::cd::session_cwd(self.session_id.as_deref()) else {
            return self.workspace.clone();
        };
        let root = tools::sandbox::absolute(&self.workspace);
        if cwd.starts_with(&root) && cwd.is_dir() {
            cwd
        } else {
            self.workspace.clone()
        }
    }

    /// The catalog, including the tools this build has not implemented. The UI
    /// shows
    /// them greyed out with a reason rather than hiding them, because a missing
    /// switch reads as a missing feature with no explanation.
    pub fn catalog(&self) -> Vec<ToolInfo> {
        let mut out = Vec::new();
        for (name, tool) in &self.tools {
            out.push(ToolInfo {
                name: name.clone(),
                description: tool.description().to_string(),
                category: tool.category().as_str().to_string(),
                default_active: DEFAULT_ACTIVE_TOOLS.contains(&name.as_str()),
                available: true,
                requires_approval: tool.requires_approval(&Value::Null),
            });
        }
        for name in UNPORTED_TOOLS {
            if out.iter().any(|info| info.name == *name) {
                continue;
            }
            let (description, category) = jynuu_core::presets::TOOL_DESCRIPTIONS
                .iter()
                .find(|(tool, _)| tool == name)
                .map(|(_, description)| (*description, "office"))
                .unwrap_or(("Not implemented yet.", "other"));
            out.push(ToolInfo {
                name: name.to_string(),
                description: description.to_string(),
                category: category.to_string(),
                default_active: true,
                available: false,
                requires_approval: false,
            });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// The tool catalog as the planner sees it. Only active, available tools,
    /// because the plan prompt is the only gate to execution.
    pub fn planner_catalog(&self, allowed_names: &[String]) -> String {
        let mut lines = Vec::new();
        for name in allowed_names {
            let Some(tool) = self.tools.get(name) else {
                continue;
            };
            let schema = tool.schema();
            let drafted = tool.drafted_parameter();
            let params = schema
                .get("properties")
                .and_then(Value::as_object)
                .map(|properties| {
                    properties
                        .keys()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            let required = schema
                .get("required")
                .and_then(Value::as_array)
                .map(|list| {
                    list.iter()
                        .filter_map(Value::as_str)
                        // A drafted parameter is not the planner's to supply.
                        // Listing it as required is how a plan came to carry a
                        // path and no body, and then fail at execution.
                        .filter(|key| Some(*key) != drafted)
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            lines.push(format!(
                "- {name}({params}){}{}: {}",
                if required.is_empty() {
                    String::new()
                } else {
                    format!(" [required: {required}]")
                },
                match drafted {
                    Some(key) => format!(" [{key}: written when the step runs - do not plan it]"),
                    None => String::new(),
                },
                tool.description()
            ));
        }
        lines.join("\n")
    }
}

/// Calls that run without an approval card: the detected test runner, and the
/// read-only/test command prefixes a coding turn needs on every step.
///
/// This is the allow half of OpenCode's `allow | ask | deny` permission rule
/// list, kept deliberately narrow. Anything with a shell separator, a
/// redirection or a pipe is not on it: `python -m unittest; del x` is not a
/// test run. `shell` itself still reports `requires_approval: true` in
/// the catalog, so Settings keeps showing the gate.
pub(crate) fn allowlisted_without_approval(name: &str, args: &Value) -> bool {
    if name == "run_tests" {
        return true;
    }
    if name != "shell" {
        return false;
    }
    let Some(line) = args.get("command").and_then(Value::as_str) else {
        return false;
    };
    let line = line.trim();
    if line.is_empty() {
        return false;
    }
    if line
        .chars()
        .any(|ch| matches!(ch, ';' | '|' | '>' | '<' | '&' | '`' | '\n' | '\r' | '%'))
    {
        return false;
    }
    const ALLOWED: &[&str] = &[
        "cargo test",
        "cargo check",
        "cargo build",
        "cargo clippy",
        "cargo fmt --check",
        "cargo metadata",
        "python -m unittest",
        "python -m pytest",
        "python -m py_compile",
        "python -m compileall",
        "python --version",
        "py -3 -m unittest",
        "py -3 -m pytest",
        "pytest",
        "npm test",
        "npm run build",
        "npm run lint",
        "go test",
        "go build",
        "tsc --noEmit",
        "npx tsc --noEmit",
    ];
    ALLOWED
        .iter()
        .any(|prefix| line == *prefix || line.starts_with(&format!("{prefix} ")))
}

fn describe(name: &str, args: &Value) -> String {
    let first = args
        .get("path")
        .or_else(|| args.get("command"))
        .or_else(|| args.get("args"))
        .or_else(|| args.get("code"))
        .or_else(|| args.get("pattern"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let verb = match name {
        "shell" => "Run command",
        "run_tests" => "Run tests",
        "git" => "Run git",
        "wait" => "Wait for",
        "cancel" => "Cancel",
        "read" => "Read",
        "write" => "Write",
        "edit" => "Edit",
        "patch" => "Apply patch",
        "grep" => "Search",
        "glob" => "Find files",
        "cd" => "Change directory",
        "move_file" => "Move",
        "organize_files" => "Organize files in",
        "delete_file" => "Delete",
        _ => "Use",
    };
    if first.is_empty() {
        format!("{verb} {name}")
    } else {
        format!("{verb}: {}", jynuu_core::json::clip(first, 120))
    }
}

// ---------------------------------------------------------------------------
// Activation file
// ---------------------------------------------------------------------------

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct ToolsConfig {
    version: u32,
    #[serde(default)]
    active: Vec<String>,
}

fn load_active(workspace: &Path, tools: &BTreeMap<String, Arc<dyn Tool>>) -> HashSet<String> {
    let path = workspace.join(TOOLS_CONFIG_FILE);
    let mut active: HashSet<String> = HashSet::new();
    let mut version = 0u32;
    if let Ok(text) = std::fs::read_to_string(&path) {
        if let Ok(config) = serde_json::from_str::<ToolsConfig>(&text) {
            version = config.version;
            active = config.active.into_iter().collect();
        }
    }

    if version < TOOLS_DEFAULTS_VERSION {
        // The file records the *old default* rather than a decision, so the
        // acting tools are added once and the version is stamped. A tool the
        // user switched off after that stays off.
        for name in ON_BY_DEFAULT_TOOLS.iter().chain(TOOLS_NEW_SINCE_V2.iter()) {
            if tools.contains_key(*name) {
                active.insert((*name).to_string());
            }
        }
        for name in DEFAULT_ACTIVE_TOOLS {
            active.insert((*name).to_string());
        }
        // A retired name the old file recorded is dropped: the tool it named
        // is no longer shipped, and leaving it in the set would show as an
        // active switch with no tool behind it.
        active.retain(|name| tools.contains_key(name) || DEFAULT_ACTIVE_TOOLS.contains(&name.as_str()));
        save_versioned(workspace, &active, TOOLS_DEFAULTS_VERSION);
        return active;
    }

    // A forced-on read is on regardless of what the file says.
    for name in DEFAULT_ACTIVE_TOOLS {
        active.insert((*name).to_string());
    }
    // A name the file mentions that this build does not ship is dropped: it
    // would otherwise sit in the set forever and never resolve.
    active.retain(|name| tools.contains_key(name) || DEFAULT_ACTIVE_TOOLS.contains(&name.as_str()));
    active
}

fn save_active(workspace: &Path, active: &HashSet<String>) {
    save_versioned(workspace, active, TOOLS_DEFAULTS_VERSION);
}

fn save_versioned(workspace: &Path, active: &HashSet<String>, version: u32) {
    if !workspace.is_dir() {
        return;
    }
    let mut list: Vec<String> = active.iter().cloned().collect();
    list.sort();
    let config = ToolsConfig { version, active: list };
    if let Ok(text) = serde_json::to_string_pretty(&config) {
        let _ = std::fs::write(workspace.join(TOOLS_CONFIG_FILE), text);
    }
}

/// A gate that allows everything. Tests and `--yes` runs use it; the API wires
// the real one to the WebSocket.
pub struct AllowAll;

#[async_trait::async_trait]
impl ApprovalGate for AllowAll {
    async fn request(&self, _request: super::ApprovalRequest) -> bool {
        true
    }
}

/// A gate that denies everything. The default when a run has no socket to ask
/// on: an unattended command must fail closed.
pub struct DenyAll;

#[async_trait::async_trait]
impl ApprovalGate for DenyAll {
    async fn request(&self, _request: super::ApprovalRequest) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace() -> PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-tools-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn a_fresh_workspace_has_the_reads_and_the_acting_tools_on() {
        let root = workspace();
        let registry = ToolRegistry::new(&root);
        for name in DEFAULT_ACTIVE_TOOLS {
            assert!(registry.is_active(name), "{name} must be on");
        }
        assert!(registry.is_active("write"));
        assert!(registry.is_active("edit"));
        assert!(registry.is_active("shell"));
        assert!(registry.is_active("patch"));
        assert!(registry.is_active("cd"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The switchover: the OpenCode ports are the tools the model sees, and
    /// the legacy tools they replaced are neither registered nor active.
    #[test]
    fn the_opencode_tools_replace_the_legacy_ones() {
        let root = workspace();
        let registry = ToolRegistry::new(&root);
        for name in [
            "read", "write", "edit", "glob", "grep", "patch", "todowrite", "shell",
            "webfetch", "websearch", "skill", "question", "subagent", "wait", "cancel",
            "cd", "classify",
        ] {
            assert!(registry.get(name).is_some(), "{name} is not registered");
            assert!(registry.is_active(name), "{name} is not active in a fresh workspace");
        }
        for name in RETIRED_TOOLS {
            assert!(
                registry.get(name).is_none(),
                "{name} was retired but is still registered"
            );
        }
        let catalog = registry.catalog();
        assert!(!catalog.iter().any(|info| RETIRED_TOOLS.contains(&info.name.as_str())));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_old_activation_file_gets_the_acting_tools_once() {
        let root = workspace();
        std::fs::write(
            root.join(TOOLS_CONFIG_FILE),
            r#"{"version": 2, "active": ["read_file", "list_directory", "search_files", "glob", "find_in_document", "find_file", "open_document"]}"#,
        )
        .unwrap();
        let registry = ToolRegistry::new(&root);
        assert!(registry.is_active("write"), "the six are added on migration");
        assert!(registry.is_active("file_inventory"), "the newest tool is added too");
        assert!(registry.is_active("patch"), "so are the coding tools");
        assert!(registry.is_active("code_outline"), "so are the coding tools");
        assert!(registry.is_active("append_line"), "and the fan-out tool");
        assert!(registry.is_active("read"), "the ported read replaces read_file");
        assert!(registry.is_active("shell"), "the ported shell replaces run_command");
        let saved = std::fs::read_to_string(root.join(TOOLS_CONFIG_FILE)).unwrap();
        // The stamped version is the constant, not a number: a bump that broke
        // this test would be a bump nobody noticed.
        assert!(saved.contains(&format!("\"version\": {TOOLS_DEFAULTS_VERSION}")));
        assert!(
            !saved.contains("read_file"),
            "a retired tool is dropped from the activation file"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_opt_out_sticks_after_the_migration() {
        let root = workspace();
        let mut registry = ToolRegistry::new(&root);
        registry.set_active("write", false).unwrap();
        // Reopening must not re-enable it: the file now records a decision.
        let reopened = ToolRegistry::new(&root);
        assert!(!reopened.is_active("write"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_ui_list_switches_tools_off_and_is_remembered() {
        let root = workspace();
        let mut registry = ToolRegistry::new(&root);
        let requested = vec!["read".to_string(), "list_directory".to_string()];
        registry.apply_requested(&requested);
        assert!(registry.is_active("read"));
        assert!(
            !registry.is_active("write"),
            "a tool the UI did not list is off for the turn"
        );
        let reopened = ToolRegistry::new(&root);
        assert!(!reopened.is_active("write"), "the choice is remembered");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_read_cannot_be_switched_off() {
        let root = workspace();
        let mut registry = ToolRegistry::new(&root);
        assert!(registry.set_active("read", false).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_preset_may_only_narrow() {
        let root = workspace();
        let registry = ToolRegistry::new(&root);
        let deck = jynuu_core::presets::get("presentation").unwrap();
        let names = registry.resolve_active_tools(
            None,
            deck.allowed_tools,
            deck.blocked_tools,
        );
        assert!(names.contains(&"read".to_string()));
        assert!(!names.contains(&"shell".to_string()));
        assert!(!names.contains(&"create_spreadsheet".to_string()));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn nothing_shipped_needs_a_python_interpreter() {
        let root = workspace();
        let registry = ToolRegistry::new(&root);
        let catalog = registry.catalog();
        assert!(
            !catalog.iter().any(|info| info.name == "run_python"),
            "run_python shells out to an interpreter this app does not ship"
        );
        for info in &catalog {
            assert!(
                !info.description.to_lowercase().contains("python"),
                "{} is described as needing Python",
                info.name
            );
        }
        for (name, description) in jynuu_core::presets::TOOL_DESCRIPTIONS {
            assert!(
                !description.to_lowercase().contains("python"),
                "{name} is described as needing Python"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_office_tools_reach_the_model_through_all_four_gates() {
        let root = workspace();
        let registry = ToolRegistry::new(&root);
        let general = jynuu_core::presets::default_preset();
        let allowed = registry.resolve_active_tools(
            None,
            general.allowed_tools,
            general.blocked_tools,
        );
        let catalog = registry.catalog();
        for name in [
            "create_presentation",
            "revise_presentation",
            "create_document",
            "read_document",
            "read_workbook",
            "revise_document",
            "create_spreadsheet",
            "edit_workbook",
            "save_style_guide",
            "export_pdf",
            "folder_read",
            "folder_replace",
            "merge_folder",
            "daily_report",
            "file_inventory",
            "organize_files",
        ] {
            assert!(registry.get(name).is_some(), "{name} is not registered");
            let info = catalog
                .iter()
                .find(|info| info.name == name)
                .unwrap_or_else(|| panic!("{name} is not in the catalog"));
            assert!(info.available, "{name} is registered but reported unported");
            assert!(registry.is_active(name), "{name} is not active in a fresh workspace");
            assert!(
                allowed.contains(&name.to_string()),
                "the general preset does not allow {name}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn every_listed_tool_is_available() {
        let root = workspace();
        let registry = ToolRegistry::new(&root);
        let catalog = registry.catalog();
        assert!(UNPORTED_TOOLS.is_empty(), "this build implements the whole catalog");
        for name in ["merge_folder", "daily_report", "file_inventory", "revise_document", "edit_workbook"] {
            let info = catalog
                .iter()
                .find(|info| info.name == name)
                .unwrap_or_else(|| panic!("{name} is not in the catalog"));
            assert!(info.available, "{name} is listed but reported unported");
        }
        assert!(catalog.iter().all(|info| info.available));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_existing_workspace_gets_the_folder_and_revision_tools_once() {
        let root = workspace();
        std::fs::write(
            root.join(TOOLS_CONFIG_FILE),
            r#"{"version": 8, "active": ["read_file", "write_file"]}"#,
        )
        .unwrap();
        let registry = ToolRegistry::new(&root);
        for name in [
            "revise_document",
            "edit_workbook",
            "save_style_guide",
            "folder_read",
            "folder_replace",
            "merge_folder",
            "daily_report",
            "file_inventory",
        ] {
            assert!(registry.is_active(name), "{name} must be on after the migration");
        }
        let saved = std::fs::read_to_string(root.join(TOOLS_CONFIG_FILE)).unwrap();
        assert!(saved.contains(&format!("\"version\": {TOOLS_DEFAULTS_VERSION}")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_commands_are_allowlisted_and_shell_metacharacters_are_not() {
        let allow = |name: &str, command: &str| {
            allowlisted_without_approval(name, &serde_json::json!({"command": command}))
        };
        assert!(allowlisted_without_approval("run_tests", &serde_json::json!({})));
        assert!(allow("shell", "python -m unittest discover -s tests -v"));
        assert!(allow("shell", "cargo test -- --nocapture"));
        assert!(allow("shell", "npm test"));
        assert!(!allow("shell", "python -m unittest; del x"));
        assert!(!allow("shell", "python -m unittest && del x"));
        assert!(!allow("shell", "python -m unittest | more"));
        assert!(!allow("shell", "rm -rf ."));
        assert!(!allow("shell", "python -m unittest > out.txt"));
    }

    #[tokio::test]
    async fn an_allowlisted_test_command_skips_the_approval_gate() {
        let root = workspace();
        let registry = ToolRegistry::new(&root);
        let cancel = tokio_util::sync::CancellationToken::new();
        // `run_tests` reaches the tool (which reports there is no test runner)
        // instead of being denied by the gate: the allow rule fired first.
        let result = registry
            .execute("run_tests", serde_json::json!({}), "call_1", false, &DenyAll, &cancel)
            .await;
        match result {
            Err(ToolError::Message(message)) => {
                assert!(message.contains("no test runner"), "{message}")
            }
            other => panic!("expected the tool's own message, got {other:?}"),
        }
        // An arbitrary command still asks, and DenyAll denies it.
        let denied = registry
            .execute(
                "shell",
                serde_json::json!({"command": "rm -rf ."}),
                "call_2",
                false,
                &DenyAll,
                &cancel,
            )
            .await;
        assert!(matches!(denied, Err(ToolError::Denied)));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The coding tools have to clear the same four gates the office tools do:
    /// registered, in the catalog, active in a fresh workspace, and allowed by
    /// the preset. A tool that fails any one of them is a tool the planner
    /// either cannot see or cannot run.
    #[test]
    fn the_coding_tools_reach_the_model_through_all_four_gates() {
        let root = workspace();
        let registry = ToolRegistry::new(&root);
        let general = jynuu_core::presets::default_preset();
        let allowed = registry.resolve_active_tools(
            None,
            general.allowed_tools,
            general.blocked_tools,
        );
        let catalog = registry.catalog();
        for name in ["delete_file", "patch", "code_outline"] {
            assert!(registry.get(name).is_some(), "{name} is not registered");
            let info = catalog
                .iter()
                .find(|info| info.name == name)
                .unwrap_or_else(|| panic!("{name} is not in the catalog"));
            assert!(info.available, "{name} is registered but reported unported");
            assert!(registry.is_active(name), "{name} is not active in a fresh workspace");
            assert!(
                allowed.contains(&name.to_string()),
                "the general preset does not allow {name}"
            );
        }
        // A deletion has no diff to read before it happens, so it is the one
        // write that asks. The catalog says so, and Settings shows it.
        let delete = catalog.iter().find(|info| info.name == "delete_file").unwrap();
        assert!(delete.requires_approval);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The office presets narrow by an allowlist, and the coding tools are not
    /// on it - a deck turn has no use for `code_outline`, and a narrower
    /// catalog is a cheaper plan. The shell floor is what keeps a code
    /// workspace working, and it is the preset's business, not the registry's.
    #[test]
    fn an_office_preset_does_not_offer_the_coding_tools() {
        let root = workspace();
        let registry = ToolRegistry::new(&root);
        let deck = jynuu_core::presets::get("presentation").unwrap();
        let names = registry.resolve_active_tools(None, deck.allowed_tools, deck.blocked_tools);
        assert!(!names.contains(&"code_outline".to_string()));
        assert!(!names.contains(&"delete_file".to_string()));
        let _ = std::fs::remove_dir_all(&root);
    }
}
