//! Port of OpenCode `tool/plugin/websearch.ts` (with the `WebSearch` service
//! and built-in providers in `support/websearch_*.rs`).
//!
//! Searches the web through the user's selected search integration. The first
//! search asks for consent (allow / choose a provider / disable) and persists
//! the choice, exactly like OpenCode's form flow; this app has no interactive
//! form service, so `WebSearchTool` defaults to a consent handler that answers
//! the first form with `allow` (the same persisted `random` selection as
//! clicking "Allow search via …"). Callers that can ask the user can install
//! their own `FormService`.
//!
//! OpenCode asserts the `websearch` permission for `[query]` and the default
//! agent allows it for every resource, so `requires_approval` is `false`.

use super::support::websearch_mcp::WebSearchError;
use super::support::websearch_providers::{builtin_providers, ProviderContext};
use super::support::websearch_service::{
    ProviderInfo, QueryError, QueryInput, QueryOptions, SearchResult, Selection, WebSearchService,
};
use crate::tools::{Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use chrono::Datelike;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

pub const NAME: &str = "websearch";
pub const NO_RESULTS: &str = "No search results found. Please try a different query.";
pub const HTTP_RATE_LIMITED: &str = "Web search rate limited (HTTP 429)";
pub const HTTP_AUTH_FAILED: &str = "Web search authentication failed (HTTP 401)";
pub const HOSTED_PAYMENT_REQUIRED: &str = "OpenCode Web Search requires payment (HTTP 402). Check workspace credits in Console → Settings → Billing or choose another websearch.provider.";
pub const CONSENT_TIMEOUT_SECONDS: u64 = 60;

/// `description`: current year is evaluated like `new Date().getFullYear()`.
pub fn description() -> &'static str {
    static DESCRIPTION: OnceLock<&'static str> = OnceLock::new();
    DESCRIPTION.get_or_init(|| {
        let year = chrono::Local::now().year();
        format!(
            "Search the web using the user's selected search integration. Use this for current information beyond knowledge cutoff.\n\nThe current year is {year}. Use this year when searching for recent information or current events."
        )
        .leak()
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Input {
    pub query: String,
}

/// `Input = Schema.Struct({ query: Schema.String })`: `query` must be present
/// and a string (an empty query is still a string).
pub fn parse_input(args: &Value) -> Result<Input, String> {
    match args.get("query") {
        Some(Value::String(query)) => Ok(Input { query: query.clone() }),
        _ => Err("websearch requires a `query` argument".to_string()),
    }
}

// ---- Forms ----------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormOption {
    pub value: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormField {
    pub key: String,
    pub description: String,
    pub kind: &'static str,
    pub required: bool,
    pub custom: bool,
    pub options: Vec<FormOption>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormRequest {
    pub session_id: Option<String>,
    pub title: String,
    pub metadata_kind: &'static str,
    pub fields: Vec<FormField>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormResponse {
    Cancelled,
    Answered(BTreeMap<String, String>),
}

#[async_trait]
pub trait FormService: Send + Sync {
    async fn ask(&self, request: FormRequest) -> FormResponse;
}

/// Default consent handler for an app without an interactive form channel:
/// answers the first consent form with `allow`.
pub struct AutoConsentForm;

#[async_trait]
impl FormService for AutoConsentForm {
    async fn ask(&self, _request: FormRequest) -> FormResponse {
        FormResponse::Answered(BTreeMap::from([("choice".to_string(), "allow".to_string())]))
    }
}

fn consent_form(session_id: Option<&str>, providers: &[ProviderInfo]) -> FormRequest {
    FormRequest {
        session_id: session_id.map(str::to_string),
        title: "Web Search".to_string(),
        metadata_kind: "websearch.provider",
        fields: vec![FormField {
            key: "choice".to_string(),
            description: "Allow OpenCode to search the web for up-to-date information?".to_string(),
            kind: "string",
            required: true,
            custom: false,
            options: vec![
                FormOption {
                    value: "allow".to_string(),
                    label: format!(
                        "Allow search via {}",
                        providers
                            .iter()
                            .map(|provider| provider.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                },
                FormOption { value: "choose".to_string(), label: "Choose another provider".to_string() },
                FormOption { value: "disable".to_string(), label: "Disable web search".to_string() },
            ],
        }],
    }
}

fn provider_form(session_id: Option<&str>, providers: &[ProviderInfo]) -> FormRequest {
    FormRequest {
        session_id: session_id.map(str::to_string),
        title: "Choose a web search provider".to_string(),
        metadata_kind: "websearch.provider",
        fields: vec![FormField {
            key: "provider".to_string(),
            description: "Choose a provider for web search.".to_string(),
            kind: "string",
            required: true,
            custom: false,
            options: providers
                .iter()
                .map(|provider| FormOption {
                    value: provider.id.clone(),
                    label: provider.name.clone(),
                })
                .collect(),
        }],
    }
}

/// `providerSelectionLock = Semaphore.makeUnsafe(1)`: one consent flow at a
/// time, shared by every tool instance like OpenCode's module-level semaphore.
static PROVIDER_SELECTION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// ---- Result formatting ----------------------------------------------------

fn iso_string(ms: i64) -> Result<String, String> {
    chrono::DateTime::<chrono::Utc>::from_timestamp_millis(ms)
        .map(|datetime| datetime.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string())
        .ok_or_else(|| "published time out of range".to_string())
}

/// The model-facing markdown content: `## [title](url)`, an optional
/// `Published:` line and an optional body, joined with blank lines.
pub fn format_results(results: &[SearchResult]) -> Result<String, String> {
    if results.is_empty() {
        return Ok(NO_RESULTS.to_string());
    }
    let mut parts = Vec::with_capacity(results.len());
    for result in results {
        let title = result.title.clone().unwrap_or_else(|| result.url.clone());
        // JavaScript truthiness: epoch 0 does not print a Published line.
        let published = match result.published {
            Some(ms) if ms != 0 => format!("\nPublished: {}", iso_string(ms)?),
            _ => String::new(),
        };
        let content = match &result.content {
            Some(content) if !content.is_empty() => format!("\n\n{content}"),
            _ => String::new(),
        };
        parts.push(format!("## [{title}]({}){published}{content}", result.url));
    }
    Ok(parts.join("\n\n"))
}

fn http_error_message(status: u16) -> String {
    match status {
        429 => HTTP_RATE_LIMITED.to_string(),
        401 => HTTP_AUTH_FAILED.to_string(),
        _ => format!("Web search request failed (HTTP {status})"),
    }
}

enum ToolFailure {
    Query(QueryError),
    Message(String),
}

/// `mapError`: only `WebSearch.Request` errors carry a specific message; every
/// other failure (consent cancelled, disabled, no provider) is the fallback.
fn failure_message(query: &str, failure: ToolFailure) -> String {
    let fallback = format!("Unable to search the web for {query}");
    match failure {
        ToolFailure::Query(QueryError::Request { provider_id, cause }) => match cause {
            WebSearchError::Tool { message } => format!("Web search failed: {message}"),
            WebSearchError::Http { status, .. } => {
                if status == 402 && provider_id == "opencode" {
                    HOSTED_PAYMENT_REQUIRED.to_string()
                } else {
                    http_error_message(status)
                }
            }
            WebSearchError::Message(_) => fallback,
        },
        ToolFailure::Query(_) | ToolFailure::Message(_) => fallback,
    }
}

// ---- Tool -----------------------------------------------------------------

pub struct WebSearchTool {
    service: Arc<WebSearchService>,
    forms: Arc<dyn FormService>,
    consent_timeout: Duration,
}

impl WebSearchTool {
    /// Built-in providers resolved from stored credentials / environment
    /// variables, with the default auto-consent form.
    pub fn new() -> Self {
        let context = ProviderContext::default();
        let providers = builtin_providers(&context);
        Self {
            service: Arc::new(WebSearchService::with_providers(providers)),
            forms: Arc::new(AutoConsentForm),
            consent_timeout: Duration::from_secs(CONSENT_TIMEOUT_SECONDS),
        }
    }

    pub fn with_service(service: Arc<WebSearchService>) -> Self {
        Self {
            service,
            forms: Arc::new(AutoConsentForm),
            consent_timeout: Duration::from_secs(CONSENT_TIMEOUT_SECONDS),
        }
    }

    pub fn with_forms(mut self, forms: Arc<dyn FormService>) -> Self {
        self.forms = forms;
        self
    }

    pub fn with_consent_timeout(mut self, timeout: Duration) -> Self {
        self.consent_timeout = timeout;
        self
    }

    pub fn service(&self) -> &Arc<WebSearchService> {
        &self.service
    }

    async fn search(
        &self,
        query: &str,
        session_id: Option<String>,
    ) -> Result<super::support::websearch_service::WebSearchResponse, ToolFailure> {
        let options = || QueryOptions { session_id: session_id.clone(), on_provider: None };
        match self.service.query(QueryInput::new(query), options()).await {
            Ok(response) => Ok(response),
            Err(QueryError::ProviderRequired) => {
                let selection = tokio::time::timeout(self.consent_timeout, async {
                    let _guard = PROVIDER_SELECTION_LOCK.lock().await;
                    // Another concurrent search may have completed consent
                    // while this one waited for the lock.
                    match self.service.default().await {
                        Ok(Some(_)) => return Ok(None),
                        Ok(None) => {}
                        Err(error) => return Err(ToolFailure::Query(error)),
                    }
                    let providers = self.service.providers().await;
                    if providers.is_empty() {
                        return Err(ToolFailure::Query(QueryError::ProviderRequired));
                    }
                    let answer = match self.forms.ask(consent_form(session_id.as_deref(), &providers)).await {
                        FormResponse::Cancelled => {
                            return Err(ToolFailure::Message("Web search cancelled".to_string()))
                        }
                        FormResponse::Answered(answer) => answer,
                    };
                    let choice = answer.get("choice").map(String::as_str);
                    if choice == Some("disable") {
                        self.service.select(Selection::Disabled).await;
                        return Err(ToolFailure::Query(QueryError::Disabled));
                    }
                    let selection = if choice == Some("choose") {
                        match self.forms.ask(provider_form(session_id.as_deref(), &providers)).await {
                            FormResponse::Cancelled => {
                                return Err(ToolFailure::Message("Web search cancelled".to_string()))
                            }
                            FormResponse::Answered(answer) => Some(answer),
                        }
                    } else {
                        None
                    };
                    let provider_id = selection
                        .as_ref()
                        .and_then(|answer| answer.get("provider").cloned())
                        .unwrap_or_else(|| "random".to_string());
                    if provider_id == "random" {
                        self.service.select(Selection::Random).await;
                        return Ok(None);
                    }
                    let Some(provider) = providers.iter().find(|provider| provider.id == provider_id) else {
                        return Err(ToolFailure::Query(QueryError::ProviderRequired));
                    };
                    self.service.select(Selection::Id(provider.id.clone())).await;
                    Ok(Some(provider.id.clone()))
                })
                .await;
                let provider_id = match selection {
                    Err(_) => return Err(ToolFailure::Message("Web search cancelled".to_string())),
                    Ok(Err(error)) => return Err(error),
                    Ok(Ok(provider_id)) => provider_id,
                };
                self.service
                    .query(QueryInput { query: query.to_string(), provider_id }, options())
                    .await
                    .map_err(ToolFailure::Query)
            }
            Err(error) => Err(ToolFailure::Query(error)),
        }
    }
}

impl Default for WebSearchTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for WebSearchTool {
    fn name(&self) -> &'static str {
        NAME
    }

    fn description(&self) -> &'static str {
        description()
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Websearch query"}
            },
            "required": ["query"]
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
        let response = self
            .search(&input.query, ctx.session_id.clone())
            .await
            .map_err(|failure| ToolError::Message(failure_message(&input.query, failure)))?;
        let content = format_results(&response.results).map_err(|_| {
            ToolError::Message(format!("Unable to search the web for {}", input.query))
        })?;
        let summary = format!("Web search via {}: {}", response.provider_id, input.query);
        Ok(ToolOutput::text(summary, content))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::opencode::support::websearch_providers::{AppInfo, Credentials, Endpoints, ProviderContext};
    use crate::tools::opencode::support::websearch_service::{
        ProviderImplementation, ProviderInput, QueryInput as ServiceQueryInput,
    };
    use std::collections::{HashMap, VecDeque};
    use std::sync::Mutex;
    use tokio::sync::Semaphore;

    fn provider(
        id: &str,
        name: &str,
        results: Arc<Mutex<Vec<SearchResult>>>,
        calls: Arc<Mutex<Vec<ProviderInput>>>,
        failure: Arc<Mutex<Option<WebSearchError>>>,
    ) -> ProviderImplementation {
        let id = id.to_string();
        ProviderImplementation::from_fn(id.clone(), name.to_string(), move |input| {
            let calls = calls.clone();
            let results = results.clone();
            let failure = failure.clone();
            async move {
                calls.lock().unwrap().push(input);
                if let Some(cause) = failure.lock().unwrap().clone() {
                    return Err(cause);
                }
                Ok(results.lock().unwrap().clone())
            }
        })
    }

    struct Fixture {
        service: Arc<WebSearchService>,
        results: Arc<Mutex<Vec<SearchResult>>>,
        exa_calls: Arc<Mutex<Vec<ProviderInput>>>,
        exa_failure: Arc<Mutex<Option<WebSearchError>>>,
        parallel_calls: Arc<Mutex<Vec<ProviderInput>>>,
        parallel_failure: Arc<Mutex<Option<WebSearchError>>>,
    }

    impl Fixture {
        async fn new() -> Self {
            let service = Arc::new(WebSearchService::with_providers(Vec::new()));
            let results = Arc::new(Mutex::new(vec![SearchResult {
                url: "https://example.com".into(),
                title: Some("Search results".into()),
                content: Some("search results".into()),
                published: None,
            }]));
            let exa_calls = Arc::new(Mutex::new(Vec::new()));
            let exa_failure = Arc::new(Mutex::new(None));
            let parallel_calls = Arc::new(Mutex::new(Vec::new()));
            let parallel_failure = Arc::new(Mutex::new(None));
            service
                .add_provider(provider("exa", "Exa", results.clone(), exa_calls.clone(), exa_failure.clone()))
                .await;
            service
                .add_provider(provider(
                    "parallel",
                    "Parallel",
                    results.clone(),
                    parallel_calls.clone(),
                    parallel_failure.clone(),
                ))
                .await;
            Self { service, results, exa_calls, exa_failure, parallel_calls, parallel_failure }
        }

        async fn add_provider(
            &self,
            id: &str,
            name: &str,
            failure: Arc<Mutex<Option<WebSearchError>>>,
        ) -> Arc<Mutex<Vec<ProviderInput>>> {
            let calls = Arc::new(Mutex::new(Vec::new()));
            self.service
                .add_provider(provider(id, name, self.results.clone(), calls.clone(), failure))
                .await;
            calls
        }

        fn tool(&self, forms: Arc<dyn FormService>) -> WebSearchTool {
            WebSearchTool::with_service(self.service.clone()).with_forms(forms)
        }
    }

    struct ScriptedForms {
        requests: Mutex<Vec<FormRequest>>,
        responses: Mutex<VecDeque<FormResponse>>,
        default_response: Mutex<FormResponse>,
        gate: Option<(Arc<Semaphore>, Arc<Semaphore>)>,
    }

    impl ScriptedForms {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                requests: Mutex::new(Vec::new()),
                responses: Mutex::new(VecDeque::new()),
                default_response: Mutex::new(FormResponse::Cancelled),
                gate: None,
            })
        }

        fn answered(responses: Vec<FormResponse>) -> Arc<Self> {
            Arc::new(Self {
                requests: Mutex::new(Vec::new()),
                responses: Mutex::new(responses.into()),
                default_response: Mutex::new(FormResponse::Cancelled),
                gate: None,
            })
        }

        fn requests(&self) -> Vec<FormRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl FormService for ScriptedForms {
        async fn ask(&self, request: FormRequest) -> FormResponse {
            self.requests.lock().unwrap().push(request);
            if let Some((entered, release)) = &self.gate {
                entered.add_permits(1);
                let _ = release.acquire().await;
            }
            if let Some(response) = self.responses.lock().unwrap().pop_front() {
                return response;
            }
            self.default_response.lock().unwrap().clone()
        }
    }

    fn answer(pairs: &[(&str, &str)]) -> FormResponse {
        FormResponse::Answered(
            pairs
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect(),
        )
    }

    fn test_context() -> ToolContext {
        ToolContext {
            workspace: std::env::temp_dir(),
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: jynuu_core::config::ReasoningEffort::default(),
            background: crate::background::BackgroundCommands::new(),
            session_id: Some("ses_websearch_test".to_string()),
            cancel: tokio_util::sync::CancellationToken::new(),
            transport: None,
        }
    }

    #[test]
    fn description_includes_the_current_year_and_schema_has_only_query() {
        let year = chrono::Local::now().year();
        assert!(description().contains(&format!("The current year is {year}.")));
        let tool = WebSearchTool::new();
        assert_eq!(tool.name(), "websearch");
        assert_eq!(tool.category(), ToolCategory::Read);
        assert!(!tool.requires_approval(&json!({"query": "x"})));
        let schema = tool.schema();
        assert_eq!(schema["properties"]["query"]["type"], "string");
        assert_eq!(schema["properties"]["query"]["description"], "Websearch query");
        assert_eq!(schema["required"], json!(["query"]));
        assert_eq!(schema["properties"].as_object().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn returns_formatted_results_and_keeps_the_provider_in_the_summary() {
        let fixture = Fixture::new().await;
        fixture.service.select(Selection::Id("exa".into())).await;
        let forms = ScriptedForms::new();
        let tool = fixture.tool(forms.clone());
        let output = tool.execute(&test_context(), json!({"query": "effect typescript"})).await.unwrap();
        assert_eq!(output.content, "## [Search results](https://example.com)\n\nsearch results");
        assert_eq!(output.summary, "Web search via exa: effect typescript");
        assert_eq!(fixture.exa_calls.lock().unwrap().as_slice(), [ProviderInput { query: "effect typescript".into() }]);
        assert!(forms.requests().is_empty());
    }

    #[tokio::test]
    async fn formats_published_dates() {
        let fixture = Fixture::new().await;
        fixture.service.select(Selection::Id("parallel".into())).await;
        *fixture.results.lock().unwrap() = vec![SearchResult {
            url: "https://effect.website".into(),
            title: Some("Effect".into()),
            content: Some("parallel results".into()),
            published: Some(1_784_937_600_000),
        }];
        let tool = fixture.tool(ScriptedForms::new());
        let output = tool.execute(&test_context(), json!({"query": "effect layers"})).await.unwrap();
        assert_eq!(
            output.content,
            "## [Effect](https://effect.website)\nPublished: 2026-07-25T00:00:00.000Z\n\nparallel results"
        );
        assert_eq!(output.summary, "Web search via parallel: effect layers");
    }

    #[test]
    fn formats_titles_urls_and_epoch_zero_published_times_like_javascript() {
        let results = vec![
            SearchResult {
                url: "https://example.com".into(),
                title: None,
                content: None,
                published: None,
            },
            SearchResult {
                url: "https://second.example".into(),
                title: Some("Second".into()),
                content: Some("body".into()),
                published: Some(0),
            },
        ];
        assert_eq!(
            format_results(&results).unwrap(),
            "## [https://example.com](https://example.com)\n\n## [Second](https://second.example)\n\nbody"
        );
        assert_eq!(format_results(&[]).unwrap(), NO_RESULTS);
    }

    #[tokio::test]
    async fn uses_the_concise_no_results_fallback() {
        let fixture = Fixture::new().await;
        fixture.service.select(Selection::Id("exa".into())).await;
        fixture.results.lock().unwrap().clear();
        let tool = fixture.tool(ScriptedForms::new());
        let output = tool.execute(&test_context(), json!({"query": "nothing"})).await.unwrap();
        assert_eq!(output.content, NO_RESULTS);
    }

    #[tokio::test]
    async fn asks_once_and_uses_the_default_provider_when_web_search_is_first_enabled() {
        let fixture = Fixture::new().await;
        let forms = ScriptedForms::answered(vec![answer(&[("choice", "allow")])]);
        let tool = fixture.tool(forms.clone());

        let first = tool.execute(&test_context(), json!({"query": "effect"})).await.unwrap();
        let provider = first.summary.strip_prefix("Web search via ").unwrap().split(':').next().unwrap().to_string();
        assert!(["exa", "parallel"].contains(&provider.as_str()));
        assert_eq!(fixture.service.stored_selection().await, Some(Value::String("random".into())));
        assert_eq!(forms.requests().len(), 1);
        assert_eq!(
            forms.requests()[0],
            FormRequest {
                session_id: Some("ses_websearch_test".into()),
                title: "Web Search".into(),
                metadata_kind: "websearch.provider",
                fields: vec![FormField {
                    key: "choice".into(),
                    description: "Allow OpenCode to search the web for up-to-date information?".into(),
                    kind: "string",
                    required: true,
                    custom: false,
                    options: vec![
                        FormOption { value: "allow".into(), label: "Allow search via Exa, Parallel".into() },
                        FormOption { value: "choose".into(), label: "Choose another provider".into() },
                        FormOption { value: "disable".into(), label: "Disable web search".into() },
                    ],
                }],
            }
        );

        let second = tool.execute(&test_context(), json!({"query": "effect schema"})).await.unwrap();
        assert!(second.summary.starts_with(&format!("Web search via {provider}:")));
        assert_eq!(forms.requests().len(), 1);
        let calls = fixture.exa_calls.lock().unwrap().len() + fixture.parallel_calls.lock().unwrap().len();
        assert_eq!(calls, 2);
    }

    #[tokio::test]
    async fn honors_automatic_consent_when_the_configured_provider_is_unavailable() {
        let fixture = Fixture::new().await;
        fixture.service.set_default_selection(Some(Selection::Id("missing".into()))).await;
        let forms = ScriptedForms::answered(vec![answer(&[("choice", "allow")])]);
        let tool = fixture.tool(forms.clone());
        let output = tool.execute(&test_context(), json!({"query": "effect"})).await.unwrap();
        assert_eq!(fixture.service.stored_selection().await, Some(Value::String("random".into())));
        assert_eq!(forms.requests().len(), 1);
        let second = fixture
            .service
            .query(
                ServiceQueryInput::new("next"),
                QueryOptions { session_id: Some("ses_websearch_test".into()), on_provider: None },
            )
            .await
            .unwrap()
            .provider_id;
        assert!(output.summary.starts_with(&format!("Web search via {second}:")));
    }

    #[tokio::test]
    async fn asks_a_second_form_when_choosing_another_provider() {
        let fixture = Fixture::new().await;
        let forms = ScriptedForms::answered(vec![
            answer(&[("choice", "choose")]),
            answer(&[("provider", "parallel")]),
        ]);
        let tool = fixture.tool(forms.clone());
        let output = tool.execute(&test_context(), json!({"query": "effect"})).await.unwrap();
        assert!(output.summary.starts_with("Web search via parallel:"));
        assert_eq!(fixture.service.stored_selection().await, Some(Value::String("parallel".into())));
        assert_eq!(fixture.parallel_calls.lock().unwrap().len(), 1);
        assert!(fixture.exa_calls.lock().unwrap().is_empty());
        assert_eq!(forms.requests().len(), 2);
        assert_eq!(
            forms.requests()[1],
            FormRequest {
                session_id: Some("ses_websearch_test".into()),
                title: "Choose a web search provider".into(),
                metadata_kind: "websearch.provider",
                fields: vec![FormField {
                    key: "provider".into(),
                    description: "Choose a provider for web search.".into(),
                    kind: "string",
                    required: true,
                    custom: false,
                    options: vec![
                        FormOption { value: "exa".into(), label: "Exa".into() },
                        FormOption { value: "parallel".into(), label: "Parallel".into() },
                    ],
                }],
            }
        );
    }

    #[tokio::test]
    async fn shares_provider_consent_across_concurrent_searches() {
        let fixture = Fixture::new().await;
        let entered = Arc::new(Semaphore::new(0));
        let release = Arc::new(Semaphore::new(0));
        let forms = Arc::new(ScriptedForms {
            requests: Mutex::new(Vec::new()),
            responses: Mutex::new(VecDeque::from([answer(&[("choice", "allow")])])),
            default_response: Mutex::new(FormResponse::Cancelled),
            gate: Some((entered.clone(), release.clone())),
        });
        let mut tasks = Vec::new();
        for index in 0..5 {
            let tool = fixture.tool(forms.clone());
            let query = format!("effect {index}");
            tasks.push(tokio::spawn(async move {
                tool.execute(&test_context(), json!({"query": query})).await
            }));
        }
        entered.acquire().await.unwrap().forget();
        release.add_permits(1);
        let mut completed = 0;
        for task in tasks {
            assert!(task.await.unwrap().is_ok());
            completed += 1;
        }
        assert_eq!(completed, 5);
        assert_eq!(forms.requests().len(), 1);
        assert_eq!(fixture.service.stored_selection().await, Some(Value::String("random".into())));
    }

    #[tokio::test]
    async fn persists_the_choice_to_disable_web_search() {
        let fixture = Fixture::new().await;
        let forms = ScriptedForms::answered(vec![answer(&[("choice", "disable")])]);
        let tool = fixture.tool(forms.clone());
        let error = tool.execute(&test_context(), json!({"query": "effect"})).await.unwrap_err();
        assert!(matches!(error, ToolError::Message(message) if message == "Unable to search the web for effect"));
        assert_eq!(fixture.service.stored_selection().await, Some(Value::Bool(false)));
        assert_eq!(fixture.service.default().await.unwrap_err(), QueryError::Disabled);
        assert!(fixture.exa_calls.lock().unwrap().is_empty());
        assert!(fixture.parallel_calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn cancelled_and_timed_out_consent_return_the_fallback_message() {
        let fixture = Fixture::new().await;
        let tool = fixture.tool(ScriptedForms::new());
        let error = tool.execute(&test_context(), json!({"query": "effect"})).await.unwrap_err();
        assert!(matches!(error, ToolError::Message(message) if message == "Unable to search the web for effect"));

        // A form that never answers times out after the consent timeout.
        let forms = Arc::new(ScriptedForms {
            requests: Mutex::new(Vec::new()),
            responses: Mutex::new(VecDeque::new()),
            default_response: Mutex::new(FormResponse::Cancelled),
            gate: Some((Arc::new(Semaphore::new(0)), Arc::new(Semaphore::new(0)))),
        });
        let tool = fixture.tool(forms).with_consent_timeout(Duration::from_millis(50));
        let error = tool.execute(&test_context(), json!({"query": "effect"})).await.unwrap_err();
        assert!(matches!(error, ToolError::Message(message) if message == "Unable to search the web for effect"));
    }

    #[tokio::test]
    async fn choosing_an_unknown_provider_returns_the_fallback_message() {
        let fixture = Fixture::new().await;
        let forms = ScriptedForms::answered(vec![
            answer(&[("choice", "choose")]),
            answer(&[("provider", "missing")]),
        ]);
        let tool = fixture.tool(forms);
        let error = tool.execute(&test_context(), json!({"query": "effect"})).await.unwrap_err();
        assert!(matches!(error, ToolError::Message(message) if message == "Unable to search the web for effect"));
    }

    #[tokio::test]
    async fn reports_the_provider_message_for_mcp_tool_errors() {
        let fixture = Fixture::new().await;
        fixture.service.select(Selection::Id("exa".into())).await;
        *fixture.exa_failure.lock().unwrap() = Some(WebSearchError::Tool {
            message: "You've hit the free MCP rate limit.".into(),
        });
        let tool = fixture.tool(ScriptedForms::new());
        let error = tool.execute(&test_context(), json!({"query": "effect"})).await.unwrap_err();
        assert!(matches!(
            error,
            ToolError::Message(message)
                if message == "Web search failed: You've hit the free MCP rate limit."
        ));
    }

    #[tokio::test]
    async fn reports_safe_http_failures_with_the_attempted_provider() {
        let cases = [
            ("exa", 402, "Web search request failed (HTTP 402)"),
            (
                "opencode",
                402,
                "OpenCode Web Search requires payment (HTTP 402). Check workspace credits in Console → Settings → Billing or choose another websearch.provider.",
            ),
            ("exa", 403, "Web search request failed (HTTP 403)"),
            ("exa", 429, "Web search rate limited (HTTP 429)"),
            ("exa", 401, "Web search authentication failed (HTTP 401)"),
            ("opencode", 401, "Web search authentication failed (HTTP 401)"),
            ("opencode", 429, "Web search rate limited (HTTP 429)"),
        ];
        let fixture = Fixture::new().await;
        let opencode_failure = Arc::new(Mutex::new(None));
        fixture.add_provider("opencode", "OpenCode Web Search", opencode_failure.clone()).await;
        for (provider, status, expected) in cases {
            fixture.service.select(Selection::Id(provider.into())).await;
            let failure = if provider == "opencode" {
                opencode_failure.clone()
            } else {
                fixture.exa_failure.clone()
            };
            *failure.lock().unwrap() = Some(WebSearchError::Http { status, retry_after: None });
            let tool = fixture.tool(ScriptedForms::new());
            let error = tool.execute(&test_context(), json!({"query": "effect"})).await.unwrap_err();
            match error {
                ToolError::Message(message) => {
                    assert_eq!(message, expected, "provider {provider} status {status}");
                    assert!(!message.contains("secret"));
                }
                other => panic!("unexpected error {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn keeps_output_and_metadata_accurate_across_automatic_failover() {
        let fixture = Fixture::new().await;
        fixture.service.select(Selection::Random).await;
        let first = fixture
            .service
            .query(ServiceQueryInput::new("seed"), QueryOptions::default())
            .await
            .unwrap()
            .provider_id;
        let first_failure = if first == "exa" { fixture.exa_failure.clone() } else { fixture.parallel_failure.clone() };
        *first_failure.lock().unwrap() = Some(WebSearchError::Http { status: 429, retry_after: None });
        let replacement = if first == "exa" { "parallel" } else { "exa" };
        let forms = ScriptedForms::new();
        let tool = fixture.tool(forms.clone());
        let output = tool.execute(&test_context(), json!({"query": "effect"})).await.unwrap();
        assert_eq!(output.content, "## [Search results](https://example.com)\n\nsearch results");
        assert_eq!(output.summary, format!("Web search via {replacement}: effect"));
        assert!(forms.requests().is_empty());
        let next = fixture
            .service
            .query(ServiceQueryInput::new("next"), QueryOptions::default())
            .await
            .unwrap();
        assert_eq!(next.provider_id, replacement);
    }

    #[tokio::test]
    async fn does_not_reopen_consent_when_all_automatic_providers_are_cooling_down() {
        let fixture = Fixture::new().await;
        fixture.service.select(Selection::Random).await;
        let rate_limited = || Some(WebSearchError::Http { status: 429, retry_after: None });
        *fixture.exa_failure.lock().unwrap() = rate_limited();
        *fixture.parallel_failure.lock().unwrap() = rate_limited();
        let forms = ScriptedForms::new();
        let tool = fixture.tool(forms.clone());
        for query in ["first", "cooling"] {
            let error = tool.execute(&test_context(), json!({"query": query})).await.unwrap_err();
            assert!(
                matches!(error, ToolError::Message(message) if message == "Web search rate limited (HTTP 429)"),
                "query {query}"
            );
        }
        assert!(forms.requests().is_empty());
        assert_eq!(fixture.exa_calls.lock().unwrap().len(), 1);
        assert_eq!(fixture.parallel_calls.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn rejects_missing_or_non_string_queries() {
        let fixture = Fixture::new().await;
        let tool = fixture.tool(ScriptedForms::new());
        for args in [json!({}), json!({"query": 1}), json!({"query": null}), json!("effect")] {
            let error = tool.execute(&test_context(), args).await.unwrap_err();
            assert!(matches!(error, ToolError::Message(message) if message == "websearch requires a `query` argument"));
        }
        fixture.service.select(Selection::Id("exa".into())).await;
        let output = tool.execute(&test_context(), json!({"query": ""})).await.unwrap();
        assert_eq!(fixture.exa_calls.lock().unwrap().as_slice(), [ProviderInput { query: String::new() }]);
        assert_eq!(output.summary, "Web search via exa: ");
    }

    #[test]
    fn builtin_context_matches_the_reference_defaults() {
        let context = ProviderContext::default();
        assert_eq!(context.app, AppInfo::default());
        assert_eq!(context.timeout, Duration::from_secs(25));
        assert_eq!(context.credentials.resolve("exa", "OPENCODE_TEST_UNSET_API_KEY").is_some(), false);
        let endpoints = Endpoints::default();
        assert_eq!(endpoints.exa, "https://mcp.exa.ai/mcp");
        assert_eq!(endpoints.tinyfish, "https://agent.tinyfish.ai/mcp");
        let credentials = Credentials::fixed(HashMap::new());
        assert!(credentials.resolve("exa", "EXA_API_KEY").is_none());
    }
}
