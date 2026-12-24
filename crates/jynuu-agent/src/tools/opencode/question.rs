//! Port of OpenCode `tool/plugin/question.ts` (with the prompt schema from
//! `@opencode/schema/question` and the non-interactive refusal from
//! `cli/src/run/noninteractive.ts`).
//!
//! `question` asks the user one or more prompts with fixed choices. The input
//! is validated against the schema, each prompt becomes a form field (`q0`,
//! `q1`, ...), and an answered form is rendered with OpenCode's exact
//! `User has answered your questions: ...` sentence.
//!
//! OpenCode asserts the `question` permission (the default agent allows it),
//! then asks a `Form`; a cancellation with a message is model-facing feedback,
//! and a bare dismissal raises `CancelledError`. This app's approval channel is
//! a boolean allow/deny card that cannot carry answers, so the default
//! [`NonInteractive`] channel reproduces the reference's non-interactive run:
//! the form is cancelled with `NON_INTERACTIVE_REFUSAL`, which the model reads
//! and continues from. Callers that can collect answers install their own
//! [`QuestionChannel`] through [`QuestionTool::with_channel`].

use crate::tools::{Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const NAME: &str = "question";

/// `description`, verbatim.
pub const DESCRIPTION: &str = "Use this tool when you genuinely need a decision or clarification from the user, whether before starting, while working, or at the end of a turn. This allows you to:
1. Gather user preferences or requirements
2. Clarify ambiguous instructions
3. Get decisions on implementation or plan choices
4. Offer choices to the user about what direction or next step to take.

Usage notes:
- Only ask when the answer cannot be resolved from the codebase or context
- A \"Type your own answer\" option is added automatically; don't include a separate option for free form answers
- Set `multiple: true` to allow selecting more than one option
- If you recommend a specific option, make that the first option in the list and add \"(Recommended)\" at the end of the label";

/// `QUESTION_CANCELLED_FEEDBACK` (`cli/src/run/noninteractive.ts`): the message
/// a non-interactive run cancels a question form with, so the model continues
/// without an answer.
pub const NON_INTERACTIVE_REFUSAL: &str = "This non-interactive run cannot ask the user questions, so the question was cancelled. Continue without an answer; make reasonable assumptions and state them.";

/// `QuestionTool.CancelledError.message`: a dismissal without a message.
pub const DISMISSED_MESSAGE: &str = "The user dismissed this question";

/// `Permission denied: question`: the failure when the `question` permission
/// is denied.
pub const PERMISSION_DENIED: &str = "Permission denied: question";

/// `Question.Prompt.options[]`: one choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    pub label: String,
    pub description: String,
}

/// `Question.Prompt`: one question with its header and choices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    pub question: String,
    pub header: String,
    pub options: Vec<Choice>,
    pub multiple: Option<bool>,
}

/// `Question.Answer = Array(String)`.
pub type Answer = Vec<String>;

/// `QuestionTool.Output`: one answer list per question, in question order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    pub answers: Vec<Answer>,
}

/// `Input = Schema.Struct({ questions: Schema.Array(Question.Prompt).check(
/// Schema.isNonEmpty()) })`.
///
/// Effect Schema requires every field of `Prompt` and each option, accepts an
/// absent or boolean `multiple`, and ignores unknown keys.
pub fn parse_input(args: &Value) -> Result<Vec<Prompt>, String> {
    let object = args
        .as_object()
        .ok_or_else(|| "question requires a `questions` array".to_string())?;
    let items = object
        .get("questions")
        .and_then(Value::as_array)
        .ok_or_else(|| "question requires a `questions` array".to_string())?;
    if items.is_empty() {
        return Err("question requires at least one question".to_string());
    }
    let mut questions = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let prompt = item
            .as_object()
            .ok_or_else(|| format!("questions[{index}] must be an object"))?;
        let question = prompt
            .get("question")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("questions[{index}].question must be a string"))?;
        let header = prompt
            .get("header")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("questions[{index}].header must be a string"))?;
        let options = prompt
            .get("options")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("questions[{index}].options must be an array"))?;
        let mut choices = Vec::with_capacity(options.len());
        for (option_index, option) in options.iter().enumerate() {
            let option = option.as_object().ok_or_else(|| {
                format!("questions[{index}].options[{option_index}] must be an object")
            })?;
            let label = option
                .get("label")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    format!("questions[{index}].options[{option_index}].label must be a string")
                })?;
            let description = option
                .get("description")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    format!(
                        "questions[{index}].options[{option_index}].description must be a string"
                    )
                })?;
            choices.push(Choice {
                label: label.to_string(),
                description: description.to_string(),
            });
        }
        let multiple = match prompt.get("multiple") {
            None => None,
            Some(Value::Bool(value)) => Some(*value),
            Some(_) => return Err(format!("questions[{index}].multiple must be a boolean")),
        };
        questions.push(Prompt {
            question: question.to_string(),
            header: header.to_string(),
            options: choices,
            multiple,
        });
    }
    Ok(questions)
}

// ---- Forms ----------------------------------------------------------------

/// `Form.Option`: `value` is the option's label, as `toField` maps it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormOption {
    pub value: String,
    pub label: String,
    pub description: String,
}

/// The subset of `Form.Field` that `toField` produces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormField {
    pub key: String,
    pub title: String,
    pub description: String,
    /// `"multiselect"` when `multiple === true`, otherwise `"string"`.
    pub kind: &'static str,
    pub options: Vec<FormOption>,
    pub custom: bool,
}

/// The `forms.ask` request `question` sends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormRequest {
    pub session_id: Option<String>,
    pub title: &'static str,
    pub kind: &'static str,
    pub fields: Vec<FormField>,
}

/// `Form.Value = String | Number | Boolean | Array(String)`.
#[derive(Debug, Clone, PartialEq)]
pub enum FormValue {
    String(String),
    Number(f64),
    Boolean(bool),
    Array(Vec<String>),
}

impl FormValue {
    /// JavaScript `String(value)` for a non-array value.
    pub fn to_js_string(&self) -> String {
        match self {
            Self::String(value) => value.clone(),
            Self::Number(value) => {
                if *value == 0.0 {
                    "0".to_string()
                } else {
                    value.to_string()
                }
            }
            Self::Boolean(value) => value.to_string(),
            Self::Array(values) => values.join(","),
        }
    }
}

/// `Form.State` narrowed to the terminal states `forms.ask` returns.
#[derive(Debug, Clone, PartialEq)]
pub enum FormResponse {
    /// `{ status: "answered", answer }`.
    Answered(BTreeMap<String, FormValue>),
    /// `{ status: "cancelled", message? }`. A message tells the asker why
    /// nobody answered, e.g. a non-interactive client.
    Cancelled { message: Option<String> },
}

/// The interactive answer channel `question` asks through.
#[async_trait]
pub trait QuestionChannel: Send + Sync {
    async fn ask(&self, request: FormRequest) -> FormResponse;
}

/// The channel for an app without interactive answers: cancels every form with
/// OpenCode's non-interactive feedback, which the model reads as ordinary tool
/// output and continues from.
pub struct NonInteractive;

#[async_trait]
impl QuestionChannel for NonInteractive {
    async fn ask(&self, _request: FormRequest) -> FormResponse {
        FormResponse::Cancelled {
            message: Some(NON_INTERACTIVE_REFUSAL.to_string()),
        }
    }
}

/// `toField(question, index)`.
pub fn to_field(question: &Prompt, index: usize) -> FormField {
    FormField {
        key: format!("q{index}"),
        title: question.header.clone(),
        description: question.question.clone(),
        kind: if question.multiple == Some(true) {
            "multiselect"
        } else {
            "string"
        },
        options: question
            .options
            .iter()
            .map(|option| FormOption {
                value: option.label.clone(),
                label: option.label.clone(),
                description: option.description.clone(),
            })
            .collect(),
        custom: true,
    }
}

/// `toModelContent(questions, answers)`.
pub fn to_model_content(questions: &[Prompt], answers: &[Answer]) -> String {
    let formatted = questions
        .iter()
        .enumerate()
        .map(|(index, question)| {
            let answer = match answers.get(index) {
                Some(answer) if !answer.is_empty() => answer.join(", "),
                _ => "Unanswered".to_string(),
            };
            format!("\"{}\"=\"{}\"", question.question, answer)
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "User has answered your questions: {formatted}. You can now continue with the user's answers in mind."
    )
}

/// The `answers` array `question.ts` builds from a form answer map: a missing
/// key is `[]`, an array is copied, and any other value becomes `[String(value)]`.
pub fn extract_answers(
    questions: &[Prompt],
    answer: &BTreeMap<String, FormValue>,
) -> Vec<Answer> {
    (0..questions.len())
        .map(|index| match answer.get(&format!("q{index}")) {
            None => Vec::new(),
            Some(FormValue::Array(values)) => values.clone(),
            Some(value) => vec![value.to_js_string()],
        })
        .collect()
}

/// The `Permission denied: question` failure.
pub fn permission_denied() -> ToolError {
    ToolError::Message(PERMISSION_DENIED.to_string())
}

pub struct QuestionTool {
    channel: Arc<dyn QuestionChannel>,
}

impl Default for QuestionTool {
    fn default() -> Self {
        Self::new()
    }
}

impl QuestionTool {
    /// Built with the non-interactive channel, which returns OpenCode's
    /// refusal for every valid call.
    pub fn new() -> Self {
        Self {
            channel: Arc::new(NonInteractive),
        }
    }

    pub fn with_channel(channel: Arc<dyn QuestionChannel>) -> Self {
        Self { channel }
    }
}

#[async_trait]
impl Tool for QuestionTool {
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
                "questions": {
                    "type": "array",
                    "description": "Questions to ask",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {
                                "type": "string",
                                "description": "Complete question"
                            },
                            "header": {
                                "type": "string",
                                "description": "Very short label (max 30 chars)"
                            },
                            "options": {
                                "type": "array",
                                "description": "Available choices",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "label": {
                                            "type": "string",
                                            "description": "Display text (1-5 words, concise)"
                                        },
                                        "description": {
                                            "type": "string",
                                            "description": "Explanation of choice"
                                        }
                                    },
                                    "required": ["label", "description"]
                                }
                            },
                            "multiple": {
                                "type": "boolean",
                                "description": "Allow selecting multiple choices"
                            }
                        },
                        "required": ["question", "header", "options"]
                    }
                }
            },
            "required": ["questions"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let questions = parse_input(&args).map_err(ToolError::Message)?;
        let request = FormRequest {
            session_id: ctx.session_id.clone(),
            title: "Questions",
            kind: "question",
            fields: questions
                .iter()
                .enumerate()
                .map(|(index, question)| to_field(question, index))
                .collect(),
        };
        let state = self.channel.ask(request).await;
        match state {
            FormResponse::Cancelled { message: Some(message) } => {
                Err(ToolError::Message(message))
            }
            FormResponse::Cancelled { message: None } => {
                Err(ToolError::Message(DISMISSED_MESSAGE.to_string()))
            }
            FormResponse::Answered(answer) => {
                let answers = extract_answers(&questions, &answer);
                let content = to_model_content(&questions, &answers);
                Ok(ToolOutput::text("Questions answered", content))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct RecordingChannel {
        response: FormResponse,
        requests: Mutex<Vec<FormRequest>>,
    }

    impl RecordingChannel {
        fn new(response: FormResponse) -> Arc<Self> {
            Arc::new(Self {
                response,
                requests: Mutex::new(Vec::new()),
            })
        }

        fn requests(&self) -> Vec<FormRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl QuestionChannel for RecordingChannel {
        async fn ask(&self, request: FormRequest) -> FormResponse {
            self.requests.lock().unwrap().push(request);
            self.response.clone()
        }
    }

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

    fn sample_args() -> Value {
        json!({
            "questions": [
                {
                    "question": "Which framework?",
                    "header": "Framework",
                    "options": [
                        {"label": "React", "description": "UI library"},
                        {"label": "Vue", "description": "Progressive framework"}
                    ],
                    "multiple": true
                },
                {
                    "question": "Add tests?",
                    "header": "Tests",
                    "options": [
                        {"label": "Yes", "description": "Add tests"},
                        {"label": "No", "description": "Skip tests"}
                    ]
                }
            ]
        })
    }

    #[test]
    fn exposes_the_reference_name_description_and_schema() {
        let tool = QuestionTool::new();
        assert_eq!(tool.name(), "question");
        assert_eq!(tool.description(), DESCRIPTION);
        assert!(tool.description().starts_with(
            "Use this tool when you genuinely need a decision or clarification from the user"
        ));
        assert_eq!(tool.category(), ToolCategory::Read);
        assert!(!tool.requires_approval(&sample_args()));
        assert_eq!(
            tool.schema(),
            json!({
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "description": "Questions to ask",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "question": {
                                    "type": "string",
                                    "description": "Complete question"
                                },
                                "header": {
                                    "type": "string",
                                    "description": "Very short label (max 30 chars)"
                                },
                                "options": {
                                    "type": "array",
                                    "description": "Available choices",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "label": {
                                                "type": "string",
                                                "description": "Display text (1-5 words, concise)"
                                            },
                                            "description": {
                                                "type": "string",
                                                "description": "Explanation of choice"
                                            }
                                        },
                                        "required": ["label", "description"]
                                    }
                                },
                                "multiple": {
                                    "type": "boolean",
                                    "description": "Allow selecting multiple choices"
                                }
                            },
                            "required": ["question", "header", "options"]
                        }
                    }
                },
                "required": ["questions"]
            })
        );
    }

    #[test]
    fn parses_and_validates_the_questions_schema() {
        let parsed = parse_input(&sample_args()).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].question, "Which framework?");
        assert_eq!(parsed[0].header, "Framework");
        assert_eq!(parsed[0].multiple, Some(true));
        assert_eq!(parsed[0].options[0].label, "React");
        assert_eq!(parsed[0].options[0].description, "UI library");
        assert_eq!(parsed[1].multiple, None);

        // `multiple: false` is a valid boolean; unknown keys are ignored.
        let parsed = parse_input(&json!({
            "extra": 1,
            "questions": [{
                "question": "Q",
                "header": "H",
                "options": [],
                "multiple": false,
                "ignored": "x"
            }]
        }))
        .unwrap();
        assert_eq!(parsed[0].multiple, Some(false));

        assert!(parse_input(&json!({})).is_err());
        assert!(parse_input(&json!({"questions": []})).is_err());
        assert!(parse_input(&json!({"questions": "nope"})).is_err());
        assert!(parse_input(&json!({"questions": ["nope"]})).is_err());
        assert!(parse_input(&json!({"questions": [{"header": "H", "options": []}]})).is_err());
        assert!(parse_input(&json!({"questions": [{"question": "Q", "options": []}]})).is_err());
        assert!(parse_input(&json!({"questions": [{"question": "Q", "header": "H"}]})).is_err());
        assert!(parse_input(&json!({"questions": [{
            "question": "Q", "header": "H", "options": [{"label": "L"}]
        }]}))
        .is_err());
        assert!(parse_input(&json!({"questions": [{
            "question": "Q", "header": "H", "options": [{"label": 1, "description": "D"}]
        }]}))
        .is_err());
        assert!(parse_input(&json!({"questions": [{
            "question": "Q", "header": "H", "options": [], "multiple": "yes"
        }]}))
        .is_err());
        assert!(parse_input(&json!({"questions": [{
            "question": "Q", "header": "H", "options": [], "multiple": null
        }]}))
        .is_err());
        assert_eq!(
            parse_input(&json!({"questions": []})).unwrap_err(),
            "question requires at least one question"
        );
        assert_eq!(
            parse_input(&json!({"questions": [{"question": 1, "header": "H", "options": []}]}))
                .unwrap_err(),
            "questions[0].question must be a string"
        );
    }

    #[tokio::test]
    async fn default_channel_returns_the_non_interactive_refusal() {
        let tool = QuestionTool::new();
        let error = tool
            .execute(&context(Some("ses_1")), sample_args())
            .await
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "This non-interactive run cannot ask the user questions, so the question was cancelled. Continue without an answer; make reasonable assumptions and state them."
        );
        assert_eq!(NON_INTERACTIVE_REFUSAL, error.to_string());

        // Invalid input fails validation before any channel is asked.
        let error = tool.execute(&context(None), json!({"questions": []})).await.unwrap_err();
        assert_eq!(error.to_string(), "question requires at least one question");
    }

    #[tokio::test]
    async fn answered_forms_render_the_reference_model_content() {
        let channel = RecordingChannel::new(FormResponse::Answered(BTreeMap::from([
            (
                "q0".to_string(),
                FormValue::Array(vec!["React".to_string(), "Vue".to_string()]),
            ),
        ])));
        let tool = QuestionTool::with_channel(channel.clone());
        let output = tool
            .execute(&context(Some("ses_42")), sample_args())
            .await
            .unwrap();

        assert_eq!(
            output.content,
            "User has answered your questions: \"Which framework?\"=\"React, Vue\", \"Add tests?\"=\"Unanswered\". You can now continue with the user's answers in mind."
        );
        assert_eq!(output.summary, "Questions answered");

        let requests = channel.requests();
        assert_eq!(requests.len(), 1);
        let request = &requests[0];
        assert_eq!(request.session_id.as_deref(), Some("ses_42"));
        assert_eq!(request.title, "Questions");
        assert_eq!(request.kind, "question");
        assert_eq!(request.fields.len(), 2);
        assert_eq!(
            request.fields[0],
            FormField {
                key: "q0".to_string(),
                title: "Framework".to_string(),
                description: "Which framework?".to_string(),
                kind: "multiselect",
                options: vec![
                    FormOption {
                        value: "React".to_string(),
                        label: "React".to_string(),
                        description: "UI library".to_string(),
                    },
                    FormOption {
                        value: "Vue".to_string(),
                        label: "Vue".to_string(),
                        description: "Progressive framework".to_string(),
                    },
                ],
                custom: true,
            }
        );
        assert_eq!(
            request.fields[1],
            FormField {
                key: "q1".to_string(),
                title: "Tests".to_string(),
                description: "Add tests?".to_string(),
                kind: "string",
                options: vec![
                    FormOption {
                        value: "Yes".to_string(),
                        label: "Yes".to_string(),
                        description: "Add tests".to_string(),
                    },
                    FormOption {
                        value: "No".to_string(),
                        label: "No".to_string(),
                        description: "Skip tests".to_string(),
                    },
                ],
                custom: true,
            }
        );
    }

    #[tokio::test]
    async fn single_values_become_one_answer_and_empty_arrays_stay_unanswered() {
        let channel = RecordingChannel::new(FormResponse::Answered(BTreeMap::from([
            ("q0".to_string(), FormValue::String("Custom".to_string())),
            ("q1".to_string(), FormValue::Number(42.0)),
            ("q2".to_string(), FormValue::Boolean(true)),
            ("q3".to_string(), FormValue::Array(Vec::new())),
        ])));
        let tool = QuestionTool::with_channel(channel);
        let args = json!({
            "questions": [
                {"question": "Q0", "header": "H0", "options": []},
                {"question": "Q1", "header": "H1", "options": []},
                {"question": "Q2", "header": "H2", "options": []},
                {"question": "Q3", "header": "H3", "options": []}
            ]
        });
        let output = tool.execute(&context(None), args).await.unwrap();
        assert_eq!(
            output.content,
            "User has answered your questions: \"Q0\"=\"Custom\", \"Q1\"=\"42\", \"Q2\"=\"true\", \"Q3\"=\"Unanswered\". You can now continue with the user's answers in mind."
        );
    }

    #[tokio::test]
    async fn cancellations_carry_the_reference_message_or_the_dismissal() {
        let channel = RecordingChannel::new(FormResponse::Cancelled {
            message: Some("The user chose to stop".to_string()),
        });
        let tool = QuestionTool::with_channel(channel);
        let error = tool.execute(&context(None), sample_args()).await.unwrap_err();
        assert_eq!(error.to_string(), "The user chose to stop");

        let channel = RecordingChannel::new(FormResponse::Cancelled { message: None });
        let tool = QuestionTool::with_channel(channel);
        let error = tool.execute(&context(None), sample_args()).await.unwrap_err();
        assert_eq!(error.to_string(), "The user dismissed this question");
        assert_eq!(DISMISSED_MESSAGE, error.to_string());
    }

    #[test]
    fn multiple_true_alone_selects_multiselect() {
        let mut prompt = Prompt {
            question: "Q".to_string(),
            header: "H".to_string(),
            options: vec![],
            multiple: None,
        };
        assert_eq!(to_field(&prompt, 0).kind, "string");
        assert_eq!(to_field(&prompt, 0).key, "q0");
        prompt.multiple = Some(false);
        assert_eq!(to_field(&prompt, 0).kind, "string");
        prompt.multiple = Some(true);
        assert_eq!(to_field(&prompt, 0).kind, "multiselect");
        assert_eq!(permission_denied().to_string(), "Permission denied: question");
    }
}
