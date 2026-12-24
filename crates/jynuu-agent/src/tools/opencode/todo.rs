//! Port of OpenCode `tool/plugin/todo.ts` + `tool/todowrite.txt`, with the
//! session todo helpers from `tui/src/util/todo.ts`.
//!
//! `todowrite` replaces the session's todo list with the full list the model
//! sends, validates every item against the `{content, status}` schema, and
//! answers with OpenCode's exact summary (`Todos updated: 1/4 completed,
//! 1 in progress, 1 pending, 1 cancelled. In progress: "Write tests"`, or
//! `Todos cleared` for an empty list). The latest list is kept per session so
//! the window can read the same working plan the model wrote.

use crate::tools::{Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

pub const NAME: &str = "todowrite";

/// `tool/todowrite.txt`, verbatim.
pub const DESCRIPTION: &str = "Create and update a todo list for the current session. The user sees it as your working plan.

Use it proactively when a task has 3 or more distinct steps, or when the user gives several tasks or asks for a todo list. Skip it for a single simple task or a purely conversational request. When in doubt, use it.

- Send the full list on every call; it replaces the previous one.
- Mark items `in_progress` when you start them and `completed` as soon as they're actually done.
- Only call it when the list changes.";

/// `Info.status`: the four statuses the input schema accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    Pending,
    InProgress,
    Completed,
    Cancelled,
}

impl TodoStatus {
    pub const ALL: [Self; 4] = [Self::Pending, Self::InProgress, Self::Completed, Self::Cancelled];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|status| status.as_str() == value)
    }
}

/// `Info`: one todo item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Todo {
    pub content: String,
    pub status: TodoStatus,
}

/// `summarize`: the exact model-facing text for a list.
pub fn summarize(todos: &[Todo]) -> String {
    if todos.is_empty() {
        return "Todos cleared".to_string();
    }
    let count = |status: TodoStatus| todos.iter().filter(|todo| todo.status == status).count();
    let mut counts = vec![format!("{}/{} completed", count(TodoStatus::Completed), todos.len())];
    for (status, label) in [
        (TodoStatus::InProgress, "in progress"),
        (TodoStatus::Pending, "pending"),
        (TodoStatus::Cancelled, "cancelled"),
    ] {
        let found = count(status);
        if found > 0 {
            counts.push(format!("{found} {label}"));
        }
    }
    let counts = counts.join(", ");
    // `JSON.stringify(todo.content)` in the TS source.
    let active: Vec<String> = todos
        .iter()
        .filter(|todo| todo.status == TodoStatus::InProgress)
        .map(|todo| serde_json::to_string(&todo.content).unwrap_or_default())
        .collect();
    if active.is_empty() {
        format!("Todos updated: {counts}")
    } else {
        format!("Todos updated: {counts}. In progress: {}", active.join(", "))
    }
}

/// `parseTodos` (`tui/src/util/todo.ts`): read a `todos` value for display.
/// Non-array input reads as empty, items without a non-empty string `content`
/// are dropped, and an unknown status reads as `pending`.
pub fn parse_todos(value: &Value) -> Vec<Todo> {
    let Some(items) = value.as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let object = item.as_object()?;
            let content = object.get("content")?.as_str().filter(|content| !content.is_empty())?;
            let status = object
                .get("status")
                .and_then(Value::as_str)
                .and_then(TodoStatus::parse)
                .unwrap_or(TodoStatus::Pending);
            Some(Todo { content: content.to_string(), status })
        })
        .collect()
}

/// `todoMarker` (`tui/src/util/todo.ts`): the glyph shown beside one item.
pub fn todo_marker(status: TodoStatus, ascii: bool) -> &'static str {
    match status {
        TodoStatus::Completed => {
            if ascii {
                "[x]"
            } else {
                "[✓]"
            }
        }
        TodoStatus::InProgress => {
            if ascii {
                "[>]"
            } else {
                "[•]"
            }
        }
        TodoStatus::Cancelled => "[-]",
        TodoStatus::Pending => "[ ]",
    }
}

/// The input schema's validation: `todos` must be an array of objects, each
/// with a string `content` and a `status` from the four literals.
pub fn parse_input(args: &Value) -> Result<Vec<Todo>, String> {
    let items = args
        .get("todos")
        .and_then(Value::as_array)
        .ok_or_else(|| "todowrite requires a `todos` array".to_string())?;
    let mut todos = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let object = item
            .as_object()
            .ok_or_else(|| format!("todos[{index}] must be an object"))?;
        let content = object
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("todos[{index}].content must be a string"))?;
        let status = object
            .get("status")
            .and_then(Value::as_str)
            .and_then(TodoStatus::parse)
            .ok_or_else(|| {
                format!(
                    "todos[{index}].status must be one of: pending, in_progress, completed, cancelled"
                )
            })?;
        todos.push(Todo { content: content.to_string(), status });
    }
    Ok(todos)
}

/// The session's todo lists, keyed by session id (the empty string when a call
/// has no session). OpenCode keeps the list in the completed `todowrite` call's
/// metadata and the window derives it from the session messages
/// (`sessionTodos`); here the tool records it as each call completes.
#[derive(Default)]
pub struct TodoStore {
    lists: Mutex<HashMap<String, Vec<Todo>>>,
}

impl TodoStore {
    fn key(session_id: Option<&str>) -> String {
        session_id.unwrap_or_default().to_string()
    }

    /// Replace the session's list with the list from a completed call.
    pub fn set(&self, session_id: Option<&str>, todos: Vec<Todo>) {
        let mut lists = self.lists.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        lists.insert(Self::key(session_id), todos);
    }

    /// The input of the latest completed `todowrite` call for the session.
    pub fn get(&self, session_id: Option<&str>) -> Vec<Todo> {
        let lists = self.lists.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        lists.get(&Self::key(session_id)).cloned().unwrap_or_default()
    }

    /// Drop the session's list, as if it never called `todowrite`.
    pub fn clear(&self, session_id: Option<&str>) {
        let mut lists = self.lists.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        lists.remove(&Self::key(session_id));
    }
}

/// The process-wide store the `todowrite` tool writes to.
pub fn store() -> &'static TodoStore {
    static STORE: OnceLock<TodoStore> = OnceLock::new();
    STORE.get_or_init(TodoStore::default)
}

/// `sessionTodos`: the current list for a session.
pub fn session_todos(session_id: Option<&str>) -> Vec<Todo> {
    store().get(session_id)
}

pub struct TodoTool;

#[async_trait]
impl Tool for TodoTool {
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
                "todos": {
                    "type": "array",
                    "description": "The updated todo list",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "description": "Brief description of the task"},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed", "cancelled"],
                                "description": "Current status of the task: pending, in_progress, completed, cancelled"
                            }
                        },
                        "required": ["content", "status"]
                    }
                }
            },
            "required": ["todos"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let todos = parse_input(&args).map_err(ToolError::Message)?;
        let content = summarize(&todos);
        store().set(ctx.session_id.as_deref(), todos);
        Ok(ToolOutput::text(content.clone(), content))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context(session_id: Option<&str>) -> ToolContext {
        ToolContext {
            workspace: std::env::temp_dir(),
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: Default::default(),
            background: crate::background::BackgroundCommands::new(),
            session_id: session_id.map(str::to_string),
            cancel: tokio_util::sync::CancellationToken::new(),
            transport: None,
        }
    }

    fn todo(content: &str, status: TodoStatus) -> Todo {
        Todo { content: content.to_string(), status }
    }

    #[test]
    fn schema_matches_the_ts_tool_definition() {
        let schema = TodoTool.schema();
        assert_eq!(schema["properties"]["todos"]["type"], "array");
        assert_eq!(schema["properties"]["todos"]["description"], "The updated todo list");
        assert_eq!(schema["properties"]["todos"]["items"]["required"], json!(["content", "status"]));
        assert_eq!(
            schema["properties"]["todos"]["items"]["properties"]["status"]["enum"],
            json!(["pending", "in_progress", "completed", "cancelled"])
        );
        assert_eq!(
            schema["properties"]["todos"]["items"]["properties"]["content"]["description"],
            "Brief description of the task"
        );
        assert_eq!(
            schema["properties"]["todos"]["items"]["properties"]["status"]["description"],
            "Current status of the task: pending, in_progress, completed, cancelled"
        );
        assert_eq!(schema["required"], json!(["todos"]));
        assert_eq!(TodoTool.name(), "todowrite");
        assert!(TodoTool.description().starts_with("Create and update a todo list for the current session."));
    }

    #[test]
    fn summarize_matches_the_ts_reference_case() {
        let todos = vec![
            todo("Write tests", TodoStatus::InProgress),
            todo("Ship it", TodoStatus::Pending),
            todo("Read the code", TodoStatus::Completed),
            todo("Rewrite everything", TodoStatus::Cancelled),
        ];
        assert_eq!(
            summarize(&todos),
            "Todos updated: 1/4 completed, 1 in progress, 1 pending, 1 cancelled. In progress: \"Write tests\""
        );
    }

    #[test]
    fn summarize_handles_empty_and_partial_lists() {
        assert_eq!(summarize(&[]), "Todos cleared");
        assert_eq!(
            summarize(&[todo("a", TodoStatus::Completed), todo("b", TodoStatus::Completed)]),
            "Todos updated: 2/2 completed"
        );
        assert_eq!(
            summarize(&[todo("a", TodoStatus::Pending), todo("b", TodoStatus::Cancelled)]),
            "Todos updated: 0/2 completed, 1 pending, 1 cancelled"
        );
        assert_eq!(
            summarize(&[todo("a", TodoStatus::Pending)]),
            "Todos updated: 0/1 completed, 1 pending"
        );
        // Only in-progress items are quoted, in list order, with JSON escaping.
        assert_eq!(
            summarize(&[
                todo("one", TodoStatus::InProgress),
                todo("say \"hi\"\nnow", TodoStatus::InProgress),
                todo("done", TodoStatus::Completed),
            ]),
            "Todos updated: 1/3 completed, 2 in progress. In progress: \"one\", \"say \\\"hi\\\"\\nnow\""
        );
    }

    #[test]
    fn parse_todos_coerces_like_the_tui_helper() {
        assert_eq!(parse_todos(&json!("nope")), Vec::<Todo>::new());
        assert_eq!(parse_todos(&json!(null)), Vec::<Todo>::new());
        let parsed = parse_todos(&json!([
            {"content": "a", "status": "in_progress"},
            {"content": "b", "status": "weird"},
            {"content": "", "status": "pending"},
            {"status": "pending"},
            "not an object",
            {"content": "c", "status": "completed"},
            {"content": "d", "status": "cancelled"},
            {"content": "e", "status": "pending"}
        ]));
        assert_eq!(
            parsed,
            vec![
                todo("a", TodoStatus::InProgress),
                todo("b", TodoStatus::Pending),
                todo("c", TodoStatus::Completed),
                todo("d", TodoStatus::Cancelled),
                todo("e", TodoStatus::Pending),
            ]
        );
    }

    #[test]
    fn todo_markers_match_the_tui_glyphs() {
        assert_eq!(todo_marker(TodoStatus::Completed, false), "[✓]");
        assert_eq!(todo_marker(TodoStatus::Completed, true), "[x]");
        assert_eq!(todo_marker(TodoStatus::InProgress, false), "[•]");
        assert_eq!(todo_marker(TodoStatus::InProgress, true), "[>]");
        assert_eq!(todo_marker(TodoStatus::Cancelled, false), "[-]");
        assert_eq!(todo_marker(TodoStatus::Cancelled, true), "[-]");
        assert_eq!(todo_marker(TodoStatus::Pending, false), "[ ]");
        assert_eq!(todo_marker(TodoStatus::Pending, true), "[ ]");
    }

    #[test]
    fn parse_input_validates_the_schema() {
        assert_eq!(
            parse_input(&json!({})).unwrap_err(),
            "todowrite requires a `todos` array"
        );
        assert_eq!(
            parse_input(&json!({"todos": "x"})).unwrap_err(),
            "todowrite requires a `todos` array"
        );
        assert_eq!(
            parse_input(&json!({"todos": ["x"]})).unwrap_err(),
            "todos[0] must be an object"
        );
        assert_eq!(
            parse_input(&json!({"todos": [{"status": "pending"}]})).unwrap_err(),
            "todos[0].content must be a string"
        );
        assert_eq!(
            parse_input(&json!({"todos": [{"content": "a", "status": "done"}]})).unwrap_err(),
            "todos[0].status must be one of: pending, in_progress, completed, cancelled"
        );
        assert_eq!(
            parse_input(&json!({"todos": [{"content": "a"}]})).unwrap_err(),
            "todos[0].status must be one of: pending, in_progress, completed, cancelled"
        );
        // Extra keys are stripped, an empty content is allowed by `Schema.String`.
        assert_eq!(
            parse_input(&json!({"todos": [{"content": "", "status": "pending", "extra": 1}]})).unwrap(),
            vec![todo("", TodoStatus::Pending)]
        );
        assert_eq!(parse_input(&json!({"todos": []})).unwrap(), vec![]);
    }

    #[tokio::test]
    async fn tool_updates_the_session_state_and_summarizes() {
        let session = "ses_todo_tool_test";
        store().clear(Some(session));
        let ctx = context(Some(session));
        let args = json!({"todos": [
            {"content": "Write tests", "status": "in_progress"},
            {"content": "Ship it", "status": "pending"},
            {"content": "Read the code", "status": "completed"},
            {"content": "Rewrite everything", "status": "cancelled"}
        ]});
        let result = TodoTool.execute(&ctx, args.clone()).await.unwrap();
        let expected =
            "Todos updated: 1/4 completed, 1 in progress, 1 pending, 1 cancelled. In progress: \"Write tests\"";
        assert_eq!(result.content, expected);
        assert_eq!(result.summary, expected);
        assert_eq!(
            session_todos(Some(session)),
            vec![
                todo("Write tests", TodoStatus::InProgress),
                todo("Ship it", TodoStatus::Pending),
                todo("Read the code", TodoStatus::Completed),
                todo("Rewrite everything", TodoStatus::Cancelled),
            ]
        );

        // The full list replaces the previous one.
        let result = TodoTool.execute(&ctx, json!({"todos": [{"content": "Only", "status": "completed"}]})).await.unwrap();
        assert_eq!(result.content, "Todos updated: 1/1 completed");
        assert_eq!(session_todos(Some(session)), vec![todo("Only", TodoStatus::Completed)]);

        // An empty list clears the session's todos.
        let result = TodoTool.execute(&ctx, json!({"todos": []})).await.unwrap();
        assert_eq!(result.content, "Todos cleared");
        assert!(session_todos(Some(session)).is_empty());
    }

    #[tokio::test]
    async fn tool_rejects_invalid_todos_without_touching_the_session() {
        let session = "ses_todo_invalid_test";
        store().clear(Some(session));
        let ctx = context(Some(session));
        TodoTool
            .execute(&ctx, json!({"todos": [{"content": "keep", "status": "pending"}]}))
            .await
            .unwrap();
        let error = TodoTool
            .execute(&ctx, json!({"todos": [{"content": "bad", "status": "nope"}]}))
            .await
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "todos[0].status must be one of: pending, in_progress, completed, cancelled"
        );
        let missing = TodoTool.execute(&ctx, json!({})).await.unwrap_err();
        assert_eq!(missing.to_string(), "todowrite requires a `todos` array");
        assert_eq!(session_todos(Some(session)), vec![todo("keep", TodoStatus::Pending)]);
    }

    #[tokio::test]
    async fn sessions_keep_separate_lists() {
        let first = "ses_todo_separate_a";
        let second = "ses_todo_separate_b";
        store().clear(Some(first));
        store().clear(Some(second));
        TodoTool
            .execute(&context(Some(first)), json!({"todos": [{"content": "one", "status": "pending"}]}))
            .await
            .unwrap();
        TodoTool
            .execute(&context(Some(second)), json!({"todos": [{"content": "two", "status": "completed"}]}))
            .await
            .unwrap();
        assert_eq!(session_todos(Some(first)), vec![todo("one", TodoStatus::Pending)]);
        assert_eq!(session_todos(Some(second)), vec![todo("two", TodoStatus::Completed)]);
        store().clear(Some(first));
        assert!(session_todos(Some(first)).is_empty());
        assert_eq!(session_todos(Some(second)), vec![todo("two", TodoStatus::Completed)]);
    }

    #[test]
    fn a_dedicated_store_keeps_and_clears_lists() {
        let store = TodoStore::default();
        assert!(store.get(None).is_empty());
        store.set(None, vec![todo("x", TodoStatus::Pending)]);
        assert_eq!(store.get(None), vec![todo("x", TodoStatus::Pending)]);
        assert!(store.get(Some("other")).is_empty());
        store.clear(None);
        assert!(store.get(None).is_empty());
    }
}
