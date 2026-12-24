//! One action of the model-led turn loop.
//!
//! The loop asks for one tool call or a finish, not a plan. The reply is
//! constrained to the same JSON shape every time, so the model cannot invent a
//! step list or a tool this turn cannot use.

use crate::planner;
use jynuu_core::presets::AgentPreset;
use jynuu_llm::ChatMessage;
use serde_json::{json, Value};

/// What the action call is given. It is the same shared preamble and history
/// the planned path uses, so the engine's prefix cache stays warm.
pub struct ActionInput<'a> {
    pub message: &'a str,
    pub history: &'a [ChatMessage],
    pub preset: &'a AgentPreset,
    pub catalog: &'a str,
    pub system_prompt: Option<&'a str>,
    pub documents: &'a [String],
    pub workspace_note: &'a str,
    pub mode_note: &'a str,
    pub tool_names: &'a [String],
    /// The loaded model's profile, so the action call renders the same system
    /// head as the plan and answer calls.
    pub model: &'a jynuu_core::profile::ModelProfile,
}

/// One action chosen by the model.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Tool {
        name: String,
        parameters: Value,
        description: String,
    },
    Finish {
        description: String,
    },
}

/// The shape one action is allowed to take. `tool: null` means "answer now".
pub fn action_schema(tool_names: &[String]) -> Value {
    let mut tools: Vec<Value> = tool_names.iter().map(|name| json!(name)).collect();
    tools.push(Value::Null);
    json!({
        "type": "object",
        "properties": {
            "tool": { "enum": tools },
            "parameters": { "type": "object" },
            "description": { "type": "string" }
        },
        "required": ["tool", "parameters", "description"],
        "additionalProperties": false
    })
}

/// The instruction for the first action call of a turn.
pub fn action_prompt(input: &ActionInput<'_>) -> String {
    let workspace = if input.workspace_note.trim().is_empty() {
        String::new()
    } else {
        format!(
            "\nThe workspace, as it is on disk right now:\n{}\n",
            input.workspace_note
        )
    };
    let bulk_rule = if input.tool_names.iter().any(|name| name == "organize_files") {
        "         - Bulk file jobs: call organize_files once to sort and rename a whole folder; \
         do not loop move_file or write a script for it. After it succeeds, do not list or read \
         the output folder or the manifest; answer from its result.\n"
    } else {
        ""
    };
    let documents = if input.documents.is_empty() {
        String::new()
    } else {
        format!(
            "\nThe user handed you these documents this turn. They are readable by \
             find_in_document and open_document even though they sit outside the workspace:\n{}\n",
            input
                .documents
                .iter()
                .map(|path| format!("- {path}"))
                .collect::<Vec<_>>()
                .join("\n")
        )
    };
    format!(
        "Work on the request with the tools. Reply with JSON only, no prose and no code fence.\n\n\
         Shape:\n\
         {{\"tool\": \"tool_name\" or null, \"parameters\": {{...}}, \"description\": \"what this step does\"}}\n\n\
         Rules:\n\
         - Choose one next action. Use a tool only when it helps. If the request asks a question, \
         read or check what you need, then set \"tool\": null to answer. Do not change files unless \
         the request asks.\n\
         - When the request asks you to test, verify, build or fix code: act, do not only read. \
         Run the tests first (use run_tests, or shell with the project's own test command), \
         read the failure, make the smallest fix with edit or write, then run the tests \
         again. Reading alone is not testing; a turn that only read and then answered has not \
         done the job. If you have already read the range you need, do not read it again.\n\
         - Only tools from the catalog above, with exactly the parameter names it lists; a tool not \
         listed does not exist.\n\
         - For write: give \"path\" and put what the file must contain in \"description\". Do \
         not put file contents in \"parameters\"; the body is written when the step runs.\n\
         - For shell: put the folder in \"workdir\"; do not write `cd folder &&` in the command.\n\
         - Read before you claim: read a named file; find_file when it is only described; \
         open_document to open one; find_in_document for where something is in a document.\n\
         - A failed call or a command with a non-zero exit code comes back to you as an \
         observation. Read it and decide: fix it, try another way, or answer and say what failed.\n\
         - Long command output shows its first and last lines and saves the full text to a file \
         named in the observation; read that file if you need the middle.\n\
         - When you have enough evidence, set \"tool\": null and answer the request. Do not describe \
         a plan or list steps in the answer.\n\
         - Do not repeat a call that just failed with the same arguments. Do not invent data.\n\
         {workspace}\
         {mode_note}\
         {bulk_rule}\
         {documents}\n\
         Request:\n{message}",
        workspace = workspace,
        mode_note = input.mode_note,
        bulk_rule = bulk_rule,
        documents = documents,
        message = input.message
    )
}

/// The first action call: shared preamble, stored conversation, then the
/// request and the loop's rules.
pub fn action_messages(input: &ActionInput<'_>) -> Vec<ChatMessage> {
    let mut messages = Vec::with_capacity(input.history.len() + 2);
    messages.push(ChatMessage::system(planner::preamble(
        input.preset,
        input.catalog,
        input.system_prompt,
        input.tool_names,
        input.model,
    )));
    messages.extend(input.history.iter().cloned());
    messages.push(ChatMessage::user(action_prompt(input)));
    messages
}

/// The observation appended after one tool call. The next action call reads it
/// as the newest user message, so the conversation grows like a chat instead of
/// rebuilding an evidence page from scratch.
pub fn observation_message(tool: &str, step: usize, success: bool, text: &str) -> String {
    observation_message_with_room(tool, step, success, text, None)
}

/// The observation with the turn's remaining work calls spelled out.
///
/// The model cannot see the meter. Without this line a run spends every call
/// reading and is cut off before it ever edits or answers; with it the last
/// calls are a decision rather than a surprise.
pub fn observation_message_with_room(
    tool: &str,
    step: usize,
    success: bool,
    text: &str,
    work_calls_left: Option<usize>,
) -> String {
    let budget = match work_calls_left {
        Some(0) => "\n\nNo work calls are left this turn: answer now with what you have.".to_string(),
        Some(1) => "\n\nCalls left this turn: 1 work call. This is the last one before the \
                    answer: act now (write, edit, or run the tests) or answer with what you \
                    have."
            .to_string(),
        Some(left) => format!(
            "\n\nCalls left this turn: {left} work calls (one more is kept for the final answer)."
        ),
        None => String::new(),
    };
    format!(
        "Observation from {tool} (step {step}, {}):\n{}\n\n\
         Choose the next action: one tool call, or set \"tool\": null to answer.{budget}",
        if success { "ok" } else { "failed" },
        if text.trim().is_empty() {
            "(no output)"
        } else {
            text.trim()
        },
    )
}

/// Read the constrained action object. A malformed reply is an error, not a
/// silent finish: the caller reports it instead of pretending the model chose
/// to answer.
pub fn parse_action(value: &Value) -> std::result::Result<Action, String> {
    let Some(object) = value.as_object() else {
        return Err("the action must be a JSON object".to_string());
    };
    let description = object
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let parameters = object.get("parameters").cloned().unwrap_or_else(|| json!({}));
    if !parameters.is_object() {
        return Err("`parameters` must be an object".to_string());
    }
    match object.get("tool") {
        Some(Value::Null) | None => Ok(Action::Finish { description }),
        Some(Value::String(name)) if !name.trim().is_empty() => Ok(Action::Tool {
            name: name.trim().to_string(),
            parameters,
            description,
        }),
        Some(Value::String(_)) => Err("`tool` is blank".to_string()),
        Some(_) => Err("`tool` must be a tool name or null".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_action_schema_closes_the_tool_list_and_allows_finish() {
        let schema = action_schema(&["read".to_string(), "write".to_string()]);
        let tools = schema
            .pointer("/properties/tool/enum")
            .and_then(Value::as_array)
            .expect("the tool enum");
        assert_eq!(tools, &vec![json!("read"), json!("write"), Value::Null]);
        assert_eq!(schema["required"], json!(["tool", "parameters", "description"]));
    }

    #[test]
    fn a_null_tool_is_a_finish_and_a_name_is_a_tool() {
        let finish = parse_action(&json!({
            "tool": null,
            "parameters": {},
            "description": "Answer the question"
        }))
        .expect("a finish");
        assert_eq!(
            finish,
            Action::Finish { description: "Answer the question".into() }
        );
        let tool = parse_action(&json!({
            "tool": "read",
            "parameters": {"path": "notes.txt"},
            "description": "Read notes.txt"
        }))
        .expect("a tool");
        assert!(matches!(tool, Action::Tool { name, .. } if name == "read"));
    }

    #[test]
    fn a_malformed_action_is_an_error_not_a_finish() {
        assert!(parse_action(&json!({"tool": 3, "parameters": {}, "description": ""})).is_err());
        assert!(parse_action(&json!({"tool": "read", "parameters": [], "description": ""})).is_err());
        assert!(parse_action(&json!("read")).is_err());
    }

    /// The model cannot see the meter, so the observation has to say how many
    /// work calls remain and when the last one is. Without the line a run
    /// spends every call reading and is cut off before it acts.
    #[test]
    fn the_observation_names_the_calls_left_and_reserves_the_answer() {
        let room = observation_message_with_room("read", 1, true, "Alpha", Some(3));
        assert!(room.contains("Calls left this turn: 3 work calls"), "{room}");
        assert!(room.contains("kept for the final answer"), "{room}");

        let last = observation_message_with_room("read", 2, true, "Alpha", Some(1));
        assert!(last.contains("Calls left this turn: 1 work call"), "{last}");
        assert!(last.contains("This is the last one before the answer"), "{last}");

        let none = observation_message_with_room("read", 3, true, "Alpha", Some(0));
        assert!(none.contains("No work calls are left this turn"), "{none}");
        assert!(none.contains("answer now"), "{none}");

        assert!(!observation_message("read", 1, true, "Alpha").contains("Calls left"));
    }

    /// "Test this app" is one task: the action prompt has to say that reading
    /// alone is not testing and that a failed test is an observation.
    #[test]
    fn the_action_prompt_tells_the_model_to_act_not_only_read() {
        let preset = jynuu_core::presets::default_preset();
        let input = ActionInput {
            message: "test this app",
            history: &[],
            preset: &preset,
            catalog: "",
            system_prompt: None,
            documents: &[],
            workspace_note: "",
            mode_note: "",
            tool_names: &[],
            model: &jynuu_core::profile::ModelProfile::default(),
        };
        let prompt = action_prompt(&input);
        assert!(prompt.contains("run_tests"), "{prompt}");
        assert!(prompt.contains("act, do not only read"), "{prompt}");
        assert!(prompt.contains("run the tests again"), "{prompt}");
    }
}
