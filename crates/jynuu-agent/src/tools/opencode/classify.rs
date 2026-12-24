//! Port of OpenCode `tool/plugin/classify.ts` (with the decision request /
//! answer schemas from `@opencode/schema/generate` and `Model.Ref.parse` from
//! `@opencode/schema/model`).
//!
//! `classify` is a fast classifier: it asks one or more predicate, choice or
//! score questions about one input and renders one line per answer, with
//! probabilities instead of text. The description, the input validation
//! messages, the model-resolution failures and the line formatting are
//! verbatim from the reference.
//!
//! OpenCode registers `classify` only while a decision model is available and
//! runs it through `ctx.experimental.generate.decisions`. This app has no
//! decision-model generation service and its engine exposes no
//! `providerID/modelID` catalog, so the tool talks to a [`DecisionService`]
//! trait instead. The default [`NoDecisionModels`] service has an empty
//! catalog: a call with no model fails with the reference's
//! `No decision model is available.`, and a named model fails with
//! `Model "<p>/<i>" is not an available decision model. ...`. A caller that
//! can classify installs its own service through [`ClassifyTool::with_service`].

use crate::tools::{Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Map, Value};
use std::sync::Arc;

pub const NAME: &str = "classify";

/// `description`, verbatim (one sentence per line).
pub const DESCRIPTION: &str = "A fast classifier: labels content, answers yes/no and rates on a scale, with probabilities instead of text. It can't reason or write.\nUse it instead of judging items yourself to label, filter or rate many of them, or for a calibrated yes/no.\n\"predicate\": how likely a statement is true. \"choice\": one value from a fixed set. \"score\": ordered levels, lowest first.\nSplit vague judgments into small checkable ones and combine them in code: instead of \"Is this review negative?\", ask \"The reviewer asks for a refund.\", \"The reviewer mentions a defect.\" and score their tone.\nAsk every question about one input in one call; run inputs in parallel.";

/// The `Part` union's annotated message, verbatim.
pub const PART_MESSAGE: &str = "Expected { type: \"text\", text } or { type: \"json\", value }. To classify one object, pass it as input itself.";

/// The question union's annotated message, verbatim.
pub const QUESTION_MESSAGE: &str = "Expected a question object, e.g. { type: \"predicate\", name: \"bug\", instructions: \"The text is a bug report.\" }";

/// The `input` union's `Parts` min-length failure.
pub const EMPTY_PARTS_MESSAGE: &str = "classify `input` parts must not be empty";

/// The `toolFailure("Unable to classify")` message.
pub const UNABLE_TO_CLASSIFY: &str = "Unable to classify";

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

/// `DecisionTextPart | DecisionJsonPart` as `Input.input` decodes to parts.
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionPart {
    Text { text: String },
    Json { value: Value },
}

/// `ChoiceValue = Schema.Union([Schema.String, Schema.Boolean])`: choice
/// values are typed: `true` and `"true"` are different values. A numeric
/// input choice (such as a 1-5 rating) is decoded to its string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChoiceValue {
    String(String),
    Boolean(bool),
}

impl ChoiceValue {
    /// JavaScript `String(value)`.
    pub fn to_js_string(&self) -> String {
        match self {
            Self::String(value) => value.clone(),
            Self::Boolean(value) => value.to_string(),
        }
    }
}

/// JavaScript `String(number)` for a finite number.
pub fn js_number_string(value: f64) -> String {
    if value == 0.0 {
        "0".to_string()
    } else {
        value.to_string()
    }
}

/// `PredicateQuestion.criteria`: what counts as true and as false.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PredicateCriteria {
    pub when_true: Option<String>,
    pub when_false: Option<String>,
}

/// One `ChoiceQuestion.choices[]` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChoiceItem {
    pub value: ChoiceValue,
    pub description: Option<String>,
}

/// One `ScoreQuestion.levels[]` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScoreLevel {
    pub label: String,
    pub description: Option<String>,
}

/// `DecisionQuestion = PredicateQuestion | ChoiceQuestion | ScoreQuestion`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Question {
    Predicate {
        name: String,
        instructions: String,
        criteria: Option<PredicateCriteria>,
    },
    Choice {
        name: String,
        instructions: String,
        choices: Vec<ChoiceItem>,
    },
    Score {
        name: String,
        instructions: String,
        levels: Vec<ScoreLevel>,
    },
}

impl Question {
    pub fn name(&self) -> &str {
        match self {
            Self::Predicate { name, .. } | Self::Choice { name, .. } | Self::Score { name, .. } => {
                name
            }
        }
    }
}

/// The parsed `Input` of `classify`.
#[derive(Debug, Clone, PartialEq)]
pub struct Input {
    pub input: Vec<DecisionPart>,
    pub questions: Vec<Question>,
    pub model: Option<String>,
}

fn required_string(object: &Map<String, Value>, key: &str) -> Result<String, ()> {
    match object.get(key) {
        Some(Value::String(value)) => Ok(value.clone()),
        _ => Err(()),
    }
}

fn optional_string(object: &Map<String, Value>, key: &str) -> Result<Option<String>, ()> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(()),
    }
}

/// `isPart` for `DecisionTextPart | DecisionJsonPart`: excess keys are
/// ignored, as Effect Schema does.
pub fn part_from_value(value: &Value) -> Option<DecisionPart> {
    let object = value.as_object()?;
    match object.get("type")?.as_str()? {
        "text" => Some(DecisionPart::Text {
            text: object.get("text")?.as_str()?.to_string(),
        }),
        "json" => Some(DecisionPart::Json {
            value: object.get("value")?.clone(),
        }),
        _ => None,
    }
}

fn parse_choice_value(value: &Value) -> Option<ChoiceValue> {
    match value {
        Value::String(text) => Some(ChoiceValue::String(text.clone())),
        Value::Bool(flag) => Some(ChoiceValue::Boolean(*flag)),
        Value::Number(number) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .map(|value| ChoiceValue::String(js_number_string(value))),
        _ => None,
    }
}

fn parse_question(value: &Value) -> Option<Question> {
    let object = value.as_object()?;
    let kind = object.get("type")?.as_str()?;
    let name = required_string(object, "name").ok()?;
    let instructions = required_string(object, "instructions").ok()?;
    match kind {
        "predicate" => {
            let criteria = match object.get("criteria") {
                None => None,
                Some(Value::Object(criteria)) => Some(PredicateCriteria {
                    when_true: optional_string(criteria, "true").ok()?,
                    when_false: optional_string(criteria, "false").ok()?,
                }),
                Some(_) => return None,
            };
            Some(Question::Predicate {
                name,
                instructions,
                criteria,
            })
        }
        "choice" => {
            let choices = object.get("choices")?.as_array()?;
            if choices.is_empty() {
                return None;
            }
            let mut items = Vec::with_capacity(choices.len());
            for choice in choices {
                let choice = choice.as_object()?;
                let value = parse_choice_value(choice.get("value")?)?;
                let description = optional_string(choice, "description").ok()?;
                items.push(ChoiceItem { value, description });
            }
            Some(Question::Choice {
                name,
                instructions,
                choices: items,
            })
        }
        "score" => {
            let levels = object.get("levels")?.as_array()?;
            if levels.is_empty() {
                return None;
            }
            let mut items = Vec::with_capacity(levels.len());
            for level in levels {
                let level = level.as_object()?;
                let label = required_string(level, "label").ok()?;
                let description = optional_string(level, "description").ok()?;
                items.push(ScoreLevel { label, description });
            }
            Some(Question::Score {
                name,
                instructions,
                levels: items,
            })
        }
        _ => None,
    }
}

fn parse_input_parts(value: &Value) -> Result<Vec<DecisionPart>, String> {
    match value {
        Value::String(text) => Ok(vec![DecisionPart::Text { text: text.clone() }]),
        Value::Array(items) => {
            if items.is_empty() {
                return Err(EMPTY_PARTS_MESSAGE.to_string());
            }
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                parts.push(part_from_value(item).ok_or_else(|| PART_MESSAGE.to_string())?);
            }
            Ok(parts)
        }
        // Any other object is one part if it is one, else one JSON part.
        Value::Object(_) => Ok(vec![part_from_value(value)
            .unwrap_or_else(|| DecisionPart::Json { value: value.clone() })]),
        _ => Err("classify `input` must be a string, parts array, or JSON object".to_string()),
    }
}

/// `Input` decoding and validation.
pub fn parse_input(args: &Value) -> Result<Input, String> {
    let object = args
        .as_object()
        .ok_or_else(|| "classify requires an `input` argument".to_string())?;
    let raw_input = object
        .get("input")
        .ok_or_else(|| "classify requires an `input` argument".to_string())?;
    let input = parse_input_parts(raw_input)?;

    let questions_value = object
        .get("questions")
        .ok_or_else(|| "classify requires a `questions` array".to_string())?;
    let questions = questions_value
        .as_array()
        .ok_or_else(|| "classify requires a `questions` array".to_string())?;
    if questions.is_empty() {
        return Err("classify requires at least one question".to_string());
    }
    let mut parsed_questions = Vec::with_capacity(questions.len());
    for question in questions {
        parsed_questions
            .push(parse_question(question).ok_or_else(|| QUESTION_MESSAGE.to_string())?);
    }

    let model = match object.get("model") {
        None => None,
        Some(Value::String(model)) => Some(model.clone()),
        Some(_) => return Err("model must be a string".to_string()),
    };

    Ok(Input {
        input,
        questions: parsed_questions,
        model,
    })
}

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

/// A decision model in the catalog: `providerID` and `id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionModel {
    pub provider_id: String,
    pub id: String,
}

impl DecisionModel {
    pub fn reference(&self) -> String {
        format!("{}/{}", self.provider_id, self.id)
    }
}

/// `Model.Ref.parse`: `providerID/modelID[#variant]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRef {
    pub provider_id: String,
    pub id: String,
    pub variant: Option<String>,
}

pub fn parse_model_ref(input: &str) -> Option<ModelRef> {
    let provider_end = input.find('/')?;
    if provider_end == 0 {
        return None;
    }
    let provider_id = &input[..provider_end];
    let rest = &input[provider_end + 1..];
    let (id, variant) = match rest.find('#') {
        Some(index) => (&rest[..index], Some(&rest[index + 1..])),
        None => (rest, None),
    };
    if id.is_empty() || provider_id.contains('#') {
        return None;
    }
    if let Some(variant) = variant {
        if variant.is_empty() || variant.contains('#') {
            return None;
        }
    }
    Some(ModelRef {
        provider_id: provider_id.to_string(),
        id: id.to_string(),
        variant: variant.map(str::to_string),
    })
}

/// `resolveModel`: picks the named decision model, or the session provider's
/// decision model, else the first available one.
pub fn resolve_model(
    models: &[DecisionModel],
    input: Option<&str>,
    session_provider: Option<&str>,
) -> Result<DecisionModel, String> {
    let input = input.filter(|value| !value.is_empty());
    match input {
        None => {
            let model = session_provider
                .and_then(|provider| models.iter().find(|model| model.provider_id == provider))
                .or_else(|| models.first());
            model
                .cloned()
                .ok_or_else(|| "No decision model is available.".to_string())
        }
        Some(text) => {
            let reference = parse_model_ref(text).ok_or_else(|| {
                format!("Invalid model \"{text}\". Use \"providerID/modelID\".")
            })?;
            models
                .iter()
                .find(|model| model.provider_id == reference.provider_id && model.id == reference.id)
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "Model \"{}/{}\" is not an available decision model. Use the models tool with type: \"decision\" to see what is available.",
                        reference.provider_id, reference.id
                    )
                })
        }
    }
}

// ---------------------------------------------------------------------------
// Answers and rendering
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct ChoiceProbability {
    pub value: ChoiceValue,
    pub probability: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScoreProbability {
    pub value: i64,
    pub label: String,
    pub probability: f64,
}

/// `DecisionAnswer = PredicateAnswer | ChoiceAnswer | ScoreAnswer | ErrorAnswer`.
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionAnswer {
    Predicate {
        name: String,
        probability: f64,
    },
    Choice {
        name: String,
        choice: ChoiceValue,
        probabilities: Vec<ChoiceProbability>,
        confidence: f64,
    },
    Score {
        name: String,
        score: f64,
        probabilities: Vec<ScoreProbability>,
        confidence: f64,
    },
    Error {
        name: String,
        reason: String,
        message: Option<String>,
    },
}

/// `DecisionResult`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionResult {
    pub answers: Vec<DecisionAnswer>,
}

/// `p = (value) => Number(value.toFixed(2))`: two decimals with trailing
/// zeros dropped, matching JavaScript's `toFixed` rounding for probabilities.
pub fn probability(value: f64) -> String {
    let rounded = (value * 100.0).round() / 100.0;
    let text = format!("{:.2}", rounded);
    let trimmed = text.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

struct OptionItem {
    label: String,
    probability: f64,
}

fn top_line(name: &str, options: Vec<OptionItem>, fallback: OptionItem) -> String {
    if options.is_empty() {
        return format!(
            "{name}: {} {}",
            fallback.label,
            probability(fallback.probability)
        );
    }
    let mut top_index = 0usize;
    for (index, option) in options.iter().enumerate() {
        if option.probability > options[top_index].probability {
            top_index = index;
        }
    }
    let top = &options[top_index];
    let mut close: Vec<&OptionItem> = options
        .iter()
        .enumerate()
        .filter(|(index, option)| *index != top_index && option.probability >= 0.1)
        .map(|(_, option)| option)
        .collect();
    close.sort_by(|left, right| {
        right
            .probability
            .partial_cmp(&left.probability)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut out = format!("{name}: {} {}", top.label, probability(top.probability));
    if !close.is_empty() {
        let alternatives = close
            .iter()
            .map(|option| format!("{} {}", option.label, probability(option.probability)))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!(" ({alternatives})"));
    }
    out
}

/// `line(answer)`: one line per answer, with other options only when they are
/// close: `area: payments 0.94 (ui 0.31)`.
pub fn line(answer: &DecisionAnswer) -> String {
    match answer {
        DecisionAnswer::Error {
            name,
            reason,
            message,
        } => {
            let suffix = match message {
                Some(message) if !message.is_empty() => format!(": {message}"),
                _ => String::new(),
            };
            format!("{name}: error {reason}{suffix}")
        }
        DecisionAnswer::Predicate { name, probability } => format!(
            "{name}: {} {}",
            *probability >= 0.5,
            super::classify::probability(probability.max(1.0 - probability))
        ),
        DecisionAnswer::Choice {
            name,
            choice,
            probabilities,
            confidence,
        } => {
            let options = probabilities
                .iter()
                .map(|item| OptionItem {
                    label: item.value.to_js_string(),
                    probability: item.probability,
                })
                .collect();
            let fallback = OptionItem {
                label: choice.to_js_string(),
                probability: *confidence,
            };
            top_line(name, options, fallback)
        }
        DecisionAnswer::Score {
            name,
            score,
            probabilities,
            confidence,
        } => {
            let options = probabilities
                .iter()
                .map(|item| OptionItem {
                    label: item.label.clone(),
                    probability: item.probability,
                })
                .collect();
            let fallback = OptionItem {
                label: js_number_string(*score),
                probability: *confidence,
            };
            top_line(name, options, fallback)
        }
    }
}

// ---------------------------------------------------------------------------
// Service
// ---------------------------------------------------------------------------

/// One `ctx.experimental.generate.decisions` request.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionRequest {
    pub model: DecisionModel,
    pub input: Vec<DecisionPart>,
    pub questions: Vec<Question>,
}

/// The decision generation service `classify` asks through.
#[async_trait]
pub trait DecisionService: Send + Sync {
    /// The available decision models (`ctx.model.list({ types: ["decision"] })`).
    fn models(&self) -> Vec<DecisionModel>;
    /// `generate.decisions`; an error becomes `Unable to classify`.
    async fn generate(&self, request: DecisionRequest) -> Result<DecisionResult, String>;
}

/// This app's default: no decision model service, so the catalog is empty.
pub struct NoDecisionModels;

#[async_trait]
impl DecisionService for NoDecisionModels {
    fn models(&self) -> Vec<DecisionModel> {
        Vec::new()
    }

    async fn generate(&self, _request: DecisionRequest) -> Result<DecisionResult, String> {
        Err("No decision model is available.".to_string())
    }
}

pub struct ClassifyTool {
    service: Arc<dyn DecisionService>,
}

impl Default for ClassifyTool {
    fn default() -> Self {
        Self::new()
    }
}

impl ClassifyTool {
    pub fn new() -> Self {
        Self {
            service: Arc::new(NoDecisionModels),
        }
    }

    pub fn with_service(service: Arc<dyn DecisionService>) -> Self {
        Self { service }
    }
}

fn input_part_schema() -> Value {
    json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["text"]},
                    "text": {"type": "string"}
                },
                "required": ["type", "text"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["json"]},
                    "value": {}
                },
                "required": ["type", "value"],
                "additionalProperties": false
            }
        ]
    })
}

fn question_schema() -> Value {
    json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["predicate"]},
                    "name": {"type": "string"},
                    "instructions": {"type": "string"},
                    "criteria": {
                        "type": "object",
                        "properties": {
                            "true": {"type": "string"},
                            "false": {"type": "string"}
                        },
                        "additionalProperties": false
                    }
                },
                "required": ["type", "name", "instructions"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["choice"]},
                    "name": {"type": "string"},
                    "instructions": {"type": "string"},
                    "choices": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "value": {
                                    "anyOf": [
                                        {"type": "string"},
                                        {"type": "boolean"},
                                        {"type": "number"}
                                    ]
                                },
                                "description": {"type": "string"}
                            },
                            "required": ["value"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["type", "name", "instructions", "choices"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["score"]},
                    "name": {"type": "string"},
                    "instructions": {"type": "string"},
                    "levels": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "description": {"type": "string"}
                            },
                            "required": ["label"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["type", "name", "instructions", "levels"],
                "additionalProperties": false
            }
        ]
    })
}

#[async_trait]
impl Tool for ClassifyTool {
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
                "input": {
                    "description": "The content to classify: text, parts, or one JSON object.",
                    "anyOf": [
                        {"type": "string"},
                        {
                            "type": "array",
                            "minItems": 1,
                            "items": input_part_schema()
                        },
                        {"type": "object"}
                    ]
                },
                "questions": {
                    "type": "array",
                    "description": "Unique names; answers are keyed by name.",
                    "minItems": 1,
                    "items": question_schema()
                },
                "model": {
                    "type": "string",
                    "description": "Omit unless the user names a decision model (\"providerID/modelID\")."
                }
            },
            "required": ["input", "questions"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, _ctx: &ToolContext, args: Value) -> ToolResult {
        let input = parse_input(&args).map_err(ToolError::Message)?;
        let models = self.service.models();
        let model = resolve_model(&models, input.model.as_deref(), None).map_err(ToolError::Message)?;
        let request = DecisionRequest {
            model: model.clone(),
            input: input.input,
            questions: input.questions,
        };
        let result = self
            .service
            .generate(request)
            .await
            .map_err(|_| ToolError::Message(UNABLE_TO_CLASSIFY.to_string()))?;
        let content = result
            .answers
            .iter()
            .map(line)
            .collect::<Vec<_>>()
            .join("\n");
        Ok(ToolOutput::text(
            format!("Classified with {}", model.reference()),
            content,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn context() -> ToolContext {
        ToolContext {
            workspace: std::env::temp_dir(),
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: Default::default(),
            background: crate::background::BackgroundCommands::new(),
            session_id: Some("ses_1".to_string()),
            cancel: tokio_util::sync::CancellationToken::new(),
            transport: None,
        }
    }

    struct FakeService {
        models: Vec<DecisionModel>,
        result: Mutex<Option<Result<DecisionResult, String>>>,
        requests: Mutex<Vec<DecisionRequest>>,
    }

    impl FakeService {
        fn new(models: Vec<DecisionModel>, result: Result<DecisionResult, String>) -> Arc<Self> {
            Arc::new(Self {
                models,
                result: Mutex::new(Some(result)),
                requests: Mutex::new(Vec::new()),
            })
        }

        fn requests(&self) -> Vec<DecisionRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl DecisionService for FakeService {
        fn models(&self) -> Vec<DecisionModel> {
            self.models.clone()
        }

        async fn generate(&self, request: DecisionRequest) -> Result<DecisionResult, String> {
            self.requests.lock().unwrap().push(request);
            self.result
                .lock()
                .unwrap()
                .clone()
                .unwrap_or_else(|| Err("no result".to_string()))
        }
    }

    fn decision_model(provider: &str, id: &str) -> DecisionModel {
        DecisionModel {
            provider_id: provider.to_string(),
            id: id.to_string(),
        }
    }

    fn sample_args() -> Value {
        json!({
            "input": "The app crashes on launch.",
            "questions": [
                {
                    "type": "predicate",
                    "name": "bug",
                    "instructions": "The text is a bug report."
                }
            ]
        })
    }

    #[test]
    fn exposes_the_reference_name_description_and_schema() {
        let tool = ClassifyTool::new();
        assert_eq!(tool.name(), "classify");
        assert_eq!(tool.description(), DESCRIPTION);
        assert_eq!(DESCRIPTION.lines().count(), 5);
        assert!(tool.description().starts_with(
            "A fast classifier: labels content, answers yes/no and rates on a scale, with probabilities instead of text."
        ));
        assert!(tool
            .description()
            .ends_with("Ask every question about one input in one call; run inputs in parallel."));
        assert_eq!(tool.category(), ToolCategory::Read);
        assert!(!tool.requires_approval(&sample_args()));
        let schema = tool.schema();
        assert_eq!(schema["required"], json!(["input", "questions"]));
        assert_eq!(schema["properties"]["input"]["description"], "The content to classify: text, parts, or one JSON object.");
        assert_eq!(
            schema["properties"]["questions"]["description"],
            "Unique names; answers are keyed by name."
        );
        assert_eq!(schema["properties"]["questions"]["minItems"], 1);
        assert_eq!(
            schema["properties"]["model"]["description"],
            "Omit unless the user names a decision model (\"providerID/modelID\")."
        );
        assert_eq!(
            schema["properties"]["questions"]["items"]["anyOf"][0]["properties"]["type"]["enum"],
            json!(["predicate"])
        );
        assert_eq!(
            schema["properties"]["questions"]["items"]["anyOf"][1]["properties"]["type"]["enum"],
            json!(["choice"])
        );
        assert_eq!(
            schema["properties"]["questions"]["items"]["anyOf"][2]["properties"]["type"]["enum"],
            json!(["score"])
        );
    }

    #[test]
    fn input_decodes_text_parts_and_objects() {
        // A string is one text part.
        let parsed = parse_input(&sample_args()).unwrap();
        assert_eq!(
            parsed.input,
            vec![DecisionPart::Text {
                text: "The app crashes on launch.".to_string()
            }]
        );
        assert_eq!(parsed.model, None);

        // An array is always parts; each must be a text or json part.
        let parsed = parse_input(&json!({
            "input": [
                {"type": "text", "text": "a"},
                {"type": "json", "value": {"k": 1}},
                {"type": "text", "text": "b", "extra": true}
            ],
            "questions": sample_args()["questions"].clone(),
            "model": "openai/classifier",
            "ignored": 1
        }))
        .unwrap();
        assert_eq!(
            parsed.input,
            vec![
                DecisionPart::Text { text: "a".to_string() },
                DecisionPart::Json { value: json!({"k": 1}) },
                DecisionPart::Text { text: "b".to_string() }
            ]
        );
        assert_eq!(parsed.model.as_deref(), Some("openai/classifier"));

        // A text or json part object is passed as itself; any other object is
        // one JSON part.
        let part = parse_input(&json!({
            "input": {"type": "text", "text": "hello"},
            "questions": sample_args()["questions"].clone()
        }))
        .unwrap();
        assert_eq!(part.input, vec![DecisionPart::Text { text: "hello".to_string() }]);
        let part = parse_input(&json!({
            "input": {"type": "json", "value": [1, 2]},
            "questions": sample_args()["questions"].clone()
        }))
        .unwrap();
        assert_eq!(part.input, vec![DecisionPart::Json { value: json!([1, 2]) }]);
        let object = json!({"id": 7, "text": "review"});
        let part = parse_input(&json!({
            "input": object,
            "questions": sample_args()["questions"].clone()
        }))
        .unwrap();
        assert_eq!(part.input, vec![DecisionPart::Json { value: object }]);

        // An object with a text type but no text is one JSON part, not a part.
        let broken = json!({"type": "text"});
        let part = parse_input(&json!({
            "input": broken,
            "questions": sample_args()["questions"].clone()
        }))
        .unwrap();
        assert_eq!(part.input, vec![DecisionPart::Json { value: broken }]);
    }

    #[test]
    fn input_validation_uses_the_reference_messages() {
        assert_eq!(
            parse_input(&json!({})).unwrap_err(),
            "classify requires an `input` argument"
        );
        assert_eq!(
            parse_input(&json!({"input": null, "questions": sample_args()["questions"].clone()}))
                .unwrap_err(),
            "classify `input` must be a string, parts array, or JSON object"
        );
        assert_eq!(
            parse_input(&json!({"input": 3, "questions": sample_args()["questions"].clone()}))
                .unwrap_err(),
            "classify `input` must be a string, parts array, or JSON object"
        );
        assert_eq!(
            parse_input(&json!({"input": [], "questions": sample_args()["questions"].clone()}))
                .unwrap_err(),
            EMPTY_PARTS_MESSAGE
        );
        assert_eq!(
            parse_input(&json!({
                "input": [{"type": "file"}],
                "questions": sample_args()["questions"].clone()
            }))
            .unwrap_err(),
            PART_MESSAGE
        );
        assert_eq!(
            parse_input(&json!({"input": "text"})).unwrap_err(),
            "classify requires a `questions` array"
        );
        assert_eq!(
            parse_input(&json!({"input": "text", "questions": "nope"})).unwrap_err(),
            "classify requires a `questions` array"
        );
        assert_eq!(
            parse_input(&json!({"input": "text", "questions": []})).unwrap_err(),
            "classify requires at least one question"
        );
        assert_eq!(
            parse_input(&json!({"input": "text", "questions": [{"type": "predicate"}]}))
                .unwrap_err(),
            QUESTION_MESSAGE
        );
        assert_eq!(
            parse_input(&json!({
                "input": "text",
                "questions": [{"type": "unknown", "name": "x", "instructions": "y"}]
            }))
            .unwrap_err(),
            QUESTION_MESSAGE
        );
        assert_eq!(
            parse_input(&json!({
                "input": "text",
                "questions": sample_args()["questions"].clone(),
                "model": 5
            }))
            .unwrap_err(),
            "model must be a string"
        );
    }

    #[test]
    fn question_variants_parse_like_the_generate_schema() {
        let parsed = parse_input(&json!({
            "input": "text",
            "questions": [
                {
                    "type": "predicate",
                    "name": "bug",
                    "instructions": "The text is a bug report.",
                    "criteria": {"true": "mentions a crash", "false": "no defect"}
                },
                {
                    "type": "choice",
                    "name": "area",
                    "instructions": "Which area?",
                    "choices": [
                        {"value": "payments", "description": "billing"},
                        {"value": true},
                        {"value": 5},
                        {"value": "ui", "extra": "ignored"}
                    ]
                },
                {
                    "type": "score",
                    "name": "tone",
                    "instructions": "How negative?",
                    "levels": [
                        {"label": "calm", "description": "neutral"},
                        {"label": "angry"}
                    ]
                }
            ]
        }))
        .unwrap();
        assert_eq!(parsed.questions.len(), 3);
        assert_eq!(
            parsed.questions[0],
            Question::Predicate {
                name: "bug".to_string(),
                instructions: "The text is a bug report.".to_string(),
                criteria: Some(PredicateCriteria {
                    when_true: Some("mentions a crash".to_string()),
                    when_false: Some("no defect".to_string()),
                })
            }
        );
        assert_eq!(
            parsed.questions[1],
            Question::Choice {
                name: "area".to_string(),
                instructions: "Which area?".to_string(),
                choices: vec![
                    ChoiceItem {
                        value: ChoiceValue::String("payments".to_string()),
                        description: Some("billing".to_string())
                    },
                    ChoiceItem {
                        value: ChoiceValue::Boolean(true),
                        description: None
                    },
                    ChoiceItem {
                        value: ChoiceValue::String("5".to_string()),
                        description: None
                    },
                    ChoiceItem {
                        value: ChoiceValue::String("ui".to_string()),
                        description: None
                    }
                ]
            }
        );
        assert_eq!(
            parsed.questions[2],
            Question::Score {
                name: "tone".to_string(),
                instructions: "How negative?".to_string(),
                levels: vec![
                    ScoreLevel {
                        label: "calm".to_string(),
                        description: Some("neutral".to_string())
                    },
                    ScoreLevel {
                        label: "angry".to_string(),
                        description: None
                    }
                ]
            }
        );
        assert_eq!(parsed.questions[1].name(), "area");

        // Choice lists and score levels need at least one entry; choice
        // values are string, boolean or finite number; criteria fields are
        // strings.
        for bad in [
            json!({"type": "choice", "name": "x", "instructions": "y", "choices": []}),
            json!({"type": "choice", "name": "x", "instructions": "y", "choices": [{"value": null}]}),
            json!({"type": "choice", "name": "x", "instructions": "y", "choices": [{"value": ["a"]}]}),
            json!({"type": "choice", "name": "x", "instructions": "y", "choices": [{"value": "a", "description": 1}]}),
            json!({"type": "score", "name": "x", "instructions": "y", "levels": []}),
            json!({"type": "score", "name": "x", "instructions": "y", "levels": [{"description": "d"}]}),
            json!({"type": "predicate", "name": "x", "instructions": "y", "criteria": null}),
            json!({"type": "predicate", "name": "x", "instructions": "y", "criteria": {"true": 1}}),
            json!({"type": "predicate", "name": 1, "instructions": "y"}),
        ] {
            assert_eq!(
                parse_input(&json!({"input": "text", "questions": [bad.clone()]})).unwrap_err(),
                QUESTION_MESSAGE,
                "{bad}"
            );
        }
    }

    #[test]
    fn model_references_parse_like_the_reference() {
        assert_eq!(
            parse_model_ref("openai/gpt-4o"),
            Some(ModelRef {
                provider_id: "openai".to_string(),
                id: "gpt-4o".to_string(),
                variant: None
            })
        );
        assert_eq!(
            parse_model_ref("openai/gpt-4o#high"),
            Some(ModelRef {
                provider_id: "openai".to_string(),
                id: "gpt-4o".to_string(),
                variant: Some("high".to_string())
            })
        );
        assert_eq!(
            parse_model_ref("a/b/c"),
            Some(ModelRef {
                provider_id: "a".to_string(),
                id: "b/c".to_string(),
                variant: None
            })
        );
        for bad in ["nope", "/x", "p/", "p/#v", "p/x#", "p/x#a#b", "a#b/c", ""] {
            assert_eq!(parse_model_ref(bad), None, "{bad}");
        }
    }

    #[test]
    fn resolve_model_uses_the_reference_messages() {
        let models = vec![decision_model("openai", "classifier"), decision_model("local", "tiny")];
        assert_eq!(
            resolve_model(&[], None, None).unwrap_err(),
            "No decision model is available."
        );
        assert_eq!(resolve_model(&models, None, None).unwrap(), models[0]);
        assert_eq!(
            resolve_model(&models, None, Some("local")).unwrap(),
            models[1]
        );
        assert_eq!(
            resolve_model(&models, None, Some("other")).unwrap(),
            models[0]
        );
        // An empty model string is falsy in the reference, so it means "no
        // model named".
        assert_eq!(resolve_model(&models, Some(""), None).unwrap(), models[0]);
        assert_eq!(
            resolve_model(&models, Some("openai/classifier"), None).unwrap(),
            models[0]
        );
        assert_eq!(
            resolve_model(&models, Some("local/tiny#fast"), None).unwrap(),
            models[1]
        );
        assert_eq!(
            resolve_model(&models, Some("bad"), None).unwrap_err(),
            "Invalid model \"bad\". Use \"providerID/modelID\"."
        );
        assert_eq!(
            resolve_model(&models, Some("openai/nope"), None).unwrap_err(),
            "Model \"openai/nope\" is not an available decision model. Use the models tool with type: \"decision\" to see what is available."
        );
        assert_eq!(
            resolve_model(&[], Some("openai/nope"), None).unwrap_err(),
            "Model \"openai/nope\" is not an available decision model. Use the models tool with type: \"decision\" to see what is available."
        );
    }

    #[test]
    fn probability_rounds_like_to_fixed_then_number() {
        assert_eq!(probability(0.0), "0");
        assert_eq!(probability(0.3), "0.3");
        assert_eq!(probability(0.94), "0.94");
        assert_eq!(probability(1.0), "1");
        assert_eq!(probability(0.125), "0.13");
        assert_eq!(probability(0.145), "0.14");
        assert_eq!(probability(0.999), "1");
        assert_eq!(probability(0.304), "0.3");
    }

    #[test]
    fn line_formats_every_answer_type() {
        assert_eq!(
            line(&DecisionAnswer::Predicate {
                name: "bug".to_string(),
                probability: 0.8
            }),
            "bug: true 0.8"
        );
        assert_eq!(
            line(&DecisionAnswer::Predicate {
                name: "bug".to_string(),
                probability: 0.3
            }),
            "bug: false 0.7"
        );
        assert_eq!(
            line(&DecisionAnswer::Predicate {
                name: "bug".to_string(),
                probability: 0.5
            }),
            "bug: true 0.5"
        );

        // Choice with close alternatives: the top label, then others at
        // >= 0.1 in descending probability.
        assert_eq!(
            line(&DecisionAnswer::Choice {
                name: "area".to_string(),
                choice: ChoiceValue::String("payments".to_string()),
                probabilities: vec![
                    ChoiceProbability {
                        value: ChoiceValue::String("ui".to_string()),
                        probability: 0.31
                    },
                    ChoiceProbability {
                        value: ChoiceValue::String("payments".to_string()),
                        probability: 0.94
                    },
                    ChoiceProbability {
                        value: ChoiceValue::String("other".to_string()),
                        probability: 0.09
                    }
                ],
                confidence: 0.94
            }),
            "area: payments 0.94 (ui 0.31)"
        );

        // Boolean and numeric choices use String(value); an empty probability
        // list falls back to the choice and confidence.
        assert_eq!(
            line(&DecisionAnswer::Choice {
                name: "flag".to_string(),
                choice: ChoiceValue::Boolean(true),
                probabilities: vec![
                    ChoiceProbability {
                        value: ChoiceValue::Boolean(true),
                        probability: 0.7
                    },
                    ChoiceProbability {
                        value: ChoiceValue::Boolean(false),
                        probability: 0.3
                    }
                ],
                confidence: 0.7
            }),
            "flag: true 0.7 (false 0.3)"
        );
        assert_eq!(
            line(&DecisionAnswer::Choice {
                name: "area".to_string(),
                choice: ChoiceValue::String("payments".to_string()),
                probabilities: vec![],
                confidence: 0.8
            }),
            "area: payments 0.8"
        );

        // Score uses each level's label; empty probabilities use the score.
        assert_eq!(
            line(&DecisionAnswer::Score {
                name: "tone".to_string(),
                score: 1.5,
                probabilities: vec![
                    ScoreProbability {
                        value: 0,
                        label: "calm".to_string(),
                        probability: 0.2
                    },
                    ScoreProbability {
                        value: 1,
                        label: "angry".to_string(),
                        probability: 0.5
                    },
                    ScoreProbability {
                        value: 2,
                        label: "furious".to_string(),
                        probability: 0.3
                    }
                ],
                confidence: 0.5
            }),
            "tone: angry 0.5 (furious 0.3, calm 0.2)"
        );
        assert_eq!(
            line(&DecisionAnswer::Score {
                name: "tone".to_string(),
                score: 2.0,
                probabilities: vec![],
                confidence: 0.6
            }),
            "tone: 2 0.6"
        );

        // Ties keep the first option as the top one.
        assert_eq!(
            line(&DecisionAnswer::Score {
                name: "tone".to_string(),
                score: 0.5,
                probabilities: vec![
                    ScoreProbability {
                        value: 0,
                        label: "low".to_string(),
                        probability: 0.5
                    },
                    ScoreProbability {
                        value: 1,
                        label: "high".to_string(),
                        probability: 0.5
                    }
                ],
                confidence: 0.5
            }),
            "tone: low 0.5 (high 0.5)"
        );

        assert_eq!(
            line(&DecisionAnswer::Error {
                name: "bug".to_string(),
                reason: "refusal".to_string(),
                message: None
            }),
            "bug: error refusal"
        );
        assert_eq!(
            line(&DecisionAnswer::Error {
                name: "bug".to_string(),
                reason: "refusal".to_string(),
                message: Some("too long".to_string())
            }),
            "bug: error refusal: too long"
        );
        assert_eq!(
            line(&DecisionAnswer::Error {
                name: "bug".to_string(),
                reason: "refusal".to_string(),
                message: Some(String::new())
            }),
            "bug: error refusal"
        );
    }

    #[tokio::test]
    async fn default_service_has_no_decision_model() {
        let tool = ClassifyTool::new();
        let error = tool.execute(&context(), sample_args()).await.unwrap_err();
        assert_eq!(error.to_string(), "No decision model is available.");

        let error = tool
            .execute(
                &context(),
                json!({
                    "input": "text",
                    "questions": sample_args()["questions"].clone(),
                    "model": "openai/classifier"
                }),
            )
            .await
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "Model \"openai/classifier\" is not an available decision model. Use the models tool with type: \"decision\" to see what is available."
        );

        // Validation fails before the catalog is consulted.
        let error = tool
            .execute(&context(), json!({"input": "text", "questions": []}))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "classify requires at least one question");
    }

    #[tokio::test]
    async fn a_decision_service_renders_answers_and_receives_the_request() {
        let service = FakeService::new(
            vec![decision_model("openai", "classifier")],
            Ok(DecisionResult {
                answers: vec![
                    DecisionAnswer::Predicate {
                        name: "bug".to_string(),
                        probability: 0.9,
                    },
                    DecisionAnswer::Error {
                        name: "area".to_string(),
                        reason: "refusal".to_string(),
                        message: Some("not enough text".to_string()),
                    },
                ],
            }),
        );
        let tool = ClassifyTool::with_service(service.clone());
        let output = tool
            .execute(
                &context(),
                json!({
                    "input": "It crashes.",
                    "questions": [
                        {"type": "predicate", "name": "bug", "instructions": "Is it a bug?"},
                        {"type": "choice", "name": "area", "instructions": "Area?",
                         "choices": [{"value": "ui"}, {"value": "billing"}]}
                    ],
                    "model": "openai/classifier"
                }),
            )
            .await
            .unwrap();
        assert_eq!(output.content, "bug: true 0.9\narea: error refusal: not enough text");
        assert_eq!(output.summary, "Classified with openai/classifier");

        let requests = service.requests();
        assert_eq!(requests.len(), 1);
        let request = &requests[0];
        assert_eq!(request.model, decision_model("openai", "classifier"));
        assert_eq!(
            request.input,
            vec![DecisionPart::Text {
                text: "It crashes.".to_string()
            }]
        );
        assert_eq!(request.questions.len(), 2);
        assert_eq!(request.questions[0].name(), "bug");
    }

    #[tokio::test]
    async fn a_failing_generation_reports_unable_to_classify() {
        let service = FakeService::new(
            vec![decision_model("openai", "classifier")],
            Err("provider timed out".to_string()),
        );
        let tool = ClassifyTool::with_service(service);
        let error = tool.execute(&context(), sample_args()).await.unwrap_err();
        assert_eq!(error.to_string(), UNABLE_TO_CLASSIFY);
        assert_eq!(error.to_string(), "Unable to classify");
    }
}
