//! Port of OpenCode `tool/plugin/skill.ts` (with the `Skill` service in
//! `support/skill.rs`, file parsing in `support/skill_file.rs`, scanning and
//! source discovery in `support/skill_scan.rs`, and guidance rendering in
//! `support/skill_instructions.rs`).
//!
//! Loads a skill's instructions and resources into the conversation. The
//! input is the skill `id`; a missing or unloadable skill answers with the
//! reference's `Unable to load skill <id>` error.
//!
//! OpenCode asserts the `skill` permission against the skill ID (and
//! `<id>@<version>` for a versioned skill) before preparing content, and the
//! default agent allows `skill`. This app's registry gates approval before
//! `execute`, so `requires_approval` is `false`; the same resources are
//! available from `SkillService::approval`.

use super::support::skill::{prepare, SkillInfo, SkillService};
use super::support::skill_scan::discover_workspace_skills;
use crate::tools::{Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

pub const NAME: &str = "skill";

/// `description`, verbatim.
pub const DESCRIPTION: &str = "Load a specialized skill's instructions and resources into the current conversation when the task at hand matches its description.\n\nThe skill ID must match an available skill or a skill explicitly referenced by the user.";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Input {
    pub id: String,
}

/// `Input = Schema.Struct({ id: Skill.ID })`: `id` must be present and a
/// string.
pub fn parse_input(args: &Value) -> Result<Input, String> {
    match args.get("id") {
        Some(Value::String(id)) => Ok(Input { id: id.clone() }),
        _ => Err("skill requires an `id` argument".to_string()),
    }
}

/// The error every failed resolve or prepare is reported as.
pub fn unable_to_load(id: &str) -> ToolError {
    ToolError::Message(format!("Unable to load skill {id}"))
}

pub struct SkillTool {
    /// A fixed registry (for callers that register skills themselves); when
    /// absent, skills are discovered from the workspace on each call.
    service: Option<Arc<SkillService>>,
}

impl Default for SkillTool {
    fn default() -> Self {
        Self::new()
    }
}

impl SkillTool {
    pub fn new() -> Self {
        Self { service: None }
    }

    pub fn with_service(service: Arc<SkillService>) -> Self {
        Self { service: Some(service) }
    }

    fn service(&self, workspace: &Path) -> Arc<SkillService> {
        match &self.service {
            Some(service) => service.clone(),
            None => Arc::new(SkillService::from_skills(discover_workspace_skills(workspace))),
        }
    }
}

#[async_trait]
impl Tool for SkillTool {
    fn name(&self) -> &'static str {
        NAME
    }

    fn description(&self) -> &'static str {
        DESCRIPTION
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "The ID of an available skill or a skill explicitly referenced by the user"
                }
            },
            "required": ["id"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let input = parse_input(&args).map_err(ToolError::Message)?;
        let service = self.service(&ctx.workspace);
        let skill = service.resolve(&input.id).ok_or_else(|| unable_to_load(&input.id))?;
        let instructions = service
            .instructions(&skill.id)
            .map_err(|_| unable_to_load(&input.id))?;
        let files = service.files(&skill.id);
        let info = SkillInfo { content: instructions, ..skill.clone() };
        let prepared = prepare(&info, files.as_deref());
        Ok(ToolOutput::text(
            format!("Loaded skill {}", skill.name),
            prepared.output,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::opencode::support::skill::{
        to_model_output, SkillFileValue, SkillOrigin,
    };
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "opencode-skill-tool-{tag}-{}-{nanos}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn context(workspace: PathBuf) -> ToolContext {
        ToolContext {
            workspace,
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: Default::default(),
            background: crate::background::BackgroundCommands::new(),
            session_id: None,
            cancel: tokio_util::sync::CancellationToken::new(),
            transport: None,
        }
    }

    #[test]
    fn exposes_the_reference_name_description_and_schema() {
        let tool = SkillTool::new();
        assert_eq!(tool.name(), "skill");
        assert_eq!(
            tool.description(),
            "Load a specialized skill's instructions and resources into the current conversation when the task at hand matches its description.\n\nThe skill ID must match an available skill or a skill explicitly referenced by the user."
        );
        assert_eq!(
            tool.schema(),
            json!({
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "The ID of an available skill or a skill explicitly referenced by the user"
                    }
                },
                "required": ["id"]
            })
        );
        assert!(!tool.requires_approval(&json!({"id": "effect"})));
    }

    #[test]
    fn parses_the_id_argument() {
        assert_eq!(parse_input(&json!({"id": "effect"})).unwrap(), Input { id: "effect".to_string() });
        assert_eq!(parse_input(&json!({"id": ""})).unwrap(), Input { id: String::new() });
        assert!(parse_input(&json!({})).is_err());
        assert!(parse_input(&json!({"id": 1})).is_err());
    }

    #[tokio::test]
    async fn loads_a_workspace_skill_with_its_files_and_reports_missing_skills() {
        let workspace = temp_dir("workspace");
        let directory = workspace.join(".agents").join("skills").join("effect");
        fs::create_dir_all(&directory).unwrap();
        fs::write(
            directory.join("SKILL.md"),
            "---\nname: Effect\ndescription: Use Effect\n---\n# Effect\n\nGuidance",
        )
        .unwrap();
        let reference = directory.join("reference.md");
        fs::write(&reference, "reference").unwrap();
        fs::write(workspace.join("secret.md"), "secret").unwrap();

        let tool = SkillTool::new();
        let ctx = context(workspace.clone());
        let output = tool.execute(&ctx, json!({"id": "effect"})).await.unwrap();
        let expected_info = SkillInfo {
            id: "effect".to_string(),
            name: "Effect".to_string(),
            description: Some("Use Effect".to_string()),
            autoinvoke: None,
            path: directory.join("SKILL.md").to_string_lossy().into_owned(),
            content: "# Effect\n\nGuidance".to_string(),
        };
        let expected = to_model_output(
            &expected_info,
            &[reference.to_string_lossy().into_owned()],
        );
        assert_eq!(output.content, expected);
        assert_eq!(output.summary, "Loaded skill Effect");
        assert!(output.content.contains(&format!(
            "Base directory for this skill: {}",
            directory.to_string_lossy()
        )));
        assert!(!output.content.contains("secret.md"));

        let error = tool.execute(&ctx, json!({"id": "missing"})).await.unwrap_err();
        assert_eq!(error.to_string(), "Unable to load skill missing");

        let error = tool.execute(&ctx, json!({})).await.unwrap_err();
        assert_eq!(error.to_string(), "skill requires an `id` argument");

        let _ = fs::remove_dir_all(&workspace);
    }

    #[tokio::test]
    async fn a_flat_root_skill_lists_no_files() {
        let workspace = temp_dir("flat");
        let directory = workspace.join("skills");
        fs::create_dir_all(&directory).unwrap();
        let flat_path = directory.join("public.md");
        fs::write(&flat_path, "---\nname: Public\ndescription: Public guidance\n---\nPublic").unwrap();
        fs::write(directory.join("other.md"), "other").unwrap();

        let tool = SkillTool::new();
        let output = tool.execute(&context(workspace.clone()), json!({"id": "public"})).await.unwrap();
        let info = SkillInfo {
            id: "public".to_string(),
            name: "Public".to_string(),
            description: Some("Public guidance".to_string()),
            autoinvoke: None,
            path: flat_path.to_string_lossy().into_owned(),
            content: "Public".to_string(),
        };
        assert_eq!(output.content, to_model_output(&info, &[]));
        assert!(output.content.contains("<skill_files>\n</skill_files>"));

        let _ = fs::remove_dir_all(&workspace);
    }

    #[tokio::test]
    async fn virtual_skills_are_prepared_as_skill_uris_without_touching_disk() {
        let service = Arc::new(SkillService::new());
        service.add(
            SkillInfo {
                id: "review".to_string(),
                name: "Review".to_string(),
                description: Some("Review".to_string()),
                autoinvoke: None,
                path: "skill://review/SKILL.md".to_string(),
                content: "# review".to_string(),
            },
            Some(vec![
                ("SKILL.md".to_string(), SkillFileValue::text("ignored")),
                ("references/b.md".to_string(), SkillFileValue::text("B")),
                ("references/a.md".to_string(), SkillFileValue::text("A")),
            ]),
            Some(SkillOrigin { server: "acme".to_string(), version: "v1".to_string() }),
        );
        let tool = SkillTool::with_service(service);
        let ctx = context(temp_dir("virtual"));
        let output = tool.execute(&ctx, json!({"id": "review"})).await.unwrap();
        let info = SkillInfo {
            id: "review".to_string(),
            name: "Review".to_string(),
            description: Some("Review".to_string()),
            autoinvoke: None,
            path: "skill://review/SKILL.md".to_string(),
            content: "This skill comes from MCP server \"acme\", not from this machine.\n\n# review".to_string(),
        };
        assert_eq!(
            output.content,
            to_model_output(
                &info,
                &[
                    "skill://review/references/a.md".to_string(),
                    "skill://review/references/b.md".to_string()
                ]
            )
        );
        assert_eq!(output.summary, "Loaded skill Review");

        let _ = fs::remove_dir_all(&ctx.workspace);
    }
}
