//! Port of OpenCode `plugin/websearch/{provider,index,exa,firecrawl,parallel,
//! perplexity,tavily,tinyfish}.ts`.
//!
//! Each built-in provider resolves its API key from a stored credential or the
//! integration's environment variable (`EXA_API_KEY`, …). OpenCode keeps
//! credentials in its integration service; this port reads explicit keys
//! supplied to `Credentials` first and then the environment variable. All six
//! providers also support keyless access, except Perplexity which is only
//! listed while a non-empty key resolves.

use super::websearch_mcp::{self, WebSearchError, DEFAULT_ACCEPT};
use super::websearch_service::{date_parse, ProviderImplementation, ProviderInput, SearchResult};
use regex::Regex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Duration;

pub const EXA_ID: &str = "exa";
pub const EXA_NAME: &str = "Exa";
pub const EXA_ENV: &str = "EXA_API_KEY";
pub const EXA_ENDPOINT: &str = "https://mcp.exa.ai/mcp";

pub const FIRECRAWL_ID: &str = "firecrawl";
pub const FIRECRAWL_NAME: &str = "Firecrawl";
pub const FIRECRAWL_ENV: &str = "FIRECRAWL_API_KEY";
pub const FIRECRAWL_ENDPOINT: &str = "https://mcp.firecrawl.dev/v2/mcp";

pub const PARALLEL_ID: &str = "parallel";
pub const PARALLEL_NAME: &str = "Parallel";
pub const PARALLEL_ENV: &str = "PARALLEL_API_KEY";
pub const PARALLEL_ENDPOINT: &str = "https://search.parallel.ai/mcp";

pub const PERPLEXITY_ID: &str = "perplexity";
pub const PERPLEXITY_NAME: &str = "Perplexity";
pub const PERPLEXITY_ENV: &str = "PERPLEXITY_API_KEY";
pub const PERPLEXITY_ENDPOINT: &str = "https://api.perplexity.ai/search";

pub const TAVILY_ID: &str = "tavily";
pub const TAVILY_NAME: &str = "Tavily";
pub const TAVILY_ENV: &str = "TAVILY_API_KEY";
pub const TAVILY_ENDPOINT: &str = "https://api.tavily.com/search";

pub const TINYFISH_ID: &str = "tinyfish";
pub const TINYFISH_NAME: &str = "TinyFish";
pub const TINYFISH_ENV: &str = "TINYFISH_API_KEY";
pub const TINYFISH_ENDPOINT: &str = "https://agent.tinyfish.ai/mcp";

/// `App.Info`: the parts of the app identity provider headers use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppInfo {
    pub name: String,
    pub version: String,
    pub channel: String,
}

impl Default for AppInfo {
    fn default() -> Self {
        Self {
            name: "opencode".to_string(),
            version: "unknown".to_string(),
            channel: "unknown".to_string(),
        }
    }
}

impl AppInfo {
    /// `App.useragent`: `opencode/${channel}/${version}/${name}`.
    pub fn useragent(&self) -> String {
        format!("opencode/{}/{}/{}", self.channel, self.version, self.name)
    }

    /// `X-Pplx-Integration`: `opencode/${version}`.
    pub fn pplx_integration(&self) -> String {
        format!("opencode/{}", self.version)
    }
}

/// `Credential.Value`: only the key variant reaches web search providers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Credential {
    Key(String),
}

impl Credential {
    pub fn key(&self) -> &str {
        match self {
            Self::Key(key) => key,
        }
    }

    /// `isKey`: a key credential with a non-empty key.
    pub fn is_key(&self) -> bool {
        match self {
            Self::Key(key) => !key.is_empty(),
        }
    }
}

/// Resolves provider keys: an explicit key credential first, then the
/// integration's environment variable. `env: Some(map)` pins the environment
/// for tests; `None` reads the process environment at resolve time.
#[derive(Clone, Default)]
pub struct Credentials {
    keys: HashMap<String, String>,
    env: Option<HashMap<String, String>>,
}

impl Credentials {
    pub fn from_env() -> Self {
        Self::default()
    }

    pub fn fixed(env: HashMap<String, String>) -> Self {
        Self { keys: HashMap::new(), env: Some(env) }
    }

    pub fn with_key(mut self, integration_id: impl Into<String>, key: impl Into<String>) -> Self {
        self.keys.insert(integration_id.into(), key.into());
        self
    }

    pub fn resolve(&self, integration_id: &str, env_name: &str) -> Option<Credential> {
        if let Some(key) = self.keys.get(integration_id) {
            return Some(Credential::Key(key.clone()));
        }
        let value = match &self.env {
            Some(map) => map.get(env_name).cloned(),
            None => std::env::var(env_name).ok(),
        };
        value.filter(|value| !value.is_empty()).map(Credential::Key)
    }
}

#[derive(Debug, Clone)]
pub struct Endpoints {
    pub exa: String,
    pub parallel: String,
    pub tavily: String,
    pub perplexity: String,
    pub firecrawl: String,
    pub tinyfish: String,
}

impl Default for Endpoints {
    fn default() -> Self {
        Self {
            exa: EXA_ENDPOINT.to_string(),
            parallel: PARALLEL_ENDPOINT.to_string(),
            tavily: TAVILY_ENDPOINT.to_string(),
            perplexity: PERPLEXITY_ENDPOINT.to_string(),
            firecrawl: FIRECRAWL_ENDPOINT.to_string(),
            tinyfish: TINYFISH_ENDPOINT.to_string(),
        }
    }
}

/// Everything a built-in provider needs: HTTP client, credential source, app
/// identity, endpoints and the 25 second request timeout.
#[derive(Clone)]
pub struct ProviderContext {
    pub client: reqwest::Client,
    pub credentials: Credentials,
    pub app: AppInfo,
    pub endpoints: Endpoints,
    pub timeout: Duration,
}

impl Default for ProviderContext {
    fn default() -> Self {
        Self {
            client: reqwest::Client::new(),
            credentials: Credentials::default(),
            app: AppInfo::default(),
            endpoints: Endpoints::default(),
            timeout: Duration::from_secs(websearch_mcp::REQUEST_TIMEOUT_SECONDS),
        }
    }
}

pub fn exa_provider(ctx: &ProviderContext) -> ProviderImplementation {
    let ctx = ctx.clone();
    ProviderImplementation::from_fn(EXA_ID, EXA_NAME, move |input| {
        let ctx = ctx.clone();
        async move { exa_execute(&ctx, input).await }
    })
}

pub fn firecrawl_provider(ctx: &ProviderContext) -> ProviderImplementation {
    let ctx = ctx.clone();
    ProviderImplementation::from_fn(FIRECRAWL_ID, FIRECRAWL_NAME, move |input| {
        let ctx = ctx.clone();
        async move { firecrawl_execute(&ctx, input).await }
    })
}

pub fn parallel_provider(ctx: &ProviderContext) -> ProviderImplementation {
    let ctx = ctx.clone();
    ProviderImplementation::from_fn(PARALLEL_ID, PARALLEL_NAME, move |input| {
        let ctx = ctx.clone();
        async move { parallel_execute(&ctx, input).await }
    })
}

pub fn perplexity_provider(ctx: &ProviderContext) -> ProviderImplementation {
    let ctx = ctx.clone();
    ProviderImplementation::from_fn(PERPLEXITY_ID, PERPLEXITY_NAME, move |input| {
        let ctx = ctx.clone();
        async move { perplexity_execute(&ctx, input).await }
    })
}

pub fn tavily_provider(ctx: &ProviderContext) -> ProviderImplementation {
    let ctx = ctx.clone();
    ProviderImplementation::from_fn(TAVILY_ID, TAVILY_NAME, move |input| {
        let ctx = ctx.clone();
        async move { tavily_execute(&ctx, input).await }
    })
}

pub fn tinyfish_provider(ctx: &ProviderContext) -> ProviderImplementation {
    let ctx = ctx.clone();
    ProviderImplementation::from_fn(TINYFISH_ID, TINYFISH_NAME, move |input| {
        let ctx = ctx.clone();
        async move { tinyfish_execute(&ctx, input).await }
    })
}

/// `WebSearchPlugins` in `plugin/websearch/index.ts`: Exa, Firecrawl, Parallel,
/// Perplexity (only while a non-empty key resolves), Tavily, TinyFish.
pub fn builtin_providers(ctx: &ProviderContext) -> Vec<ProviderImplementation> {
    let mut providers = vec![exa_provider(ctx), firecrawl_provider(ctx), parallel_provider(ctx)];
    let perplexity_key = ctx
        .credentials
        .resolve(PERPLEXITY_ID, PERPLEXITY_ENV)
        .map(|credential| credential.is_key())
        .unwrap_or(false);
    if perplexity_key {
        providers.push(perplexity_provider(ctx));
    }
    providers.push(tavily_provider(ctx));
    providers.push(tinyfish_provider(ctx));
    providers
}

// ---- Shared helpers -------------------------------------------------------

fn as_object<'a>(
    value: &'a Value,
    what: &str,
) -> Result<&'a serde_json::Map<String, Value>, String> {
    value
        .as_object()
        .ok_or_else(|| format!("{what} was not an object"))
}

fn required_string(
    object: &serde_json::Map<String, Value>,
    key: &str,
    what: &str,
) -> Result<String, String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("{what} `{key}` was not a string"))
}

/// `Schema.NullOr(Schema.String).pipe(Schema.optional)`: missing or null is
/// `None`, a string is `Some`, anything else fails the decode.
fn optional_nullable_string(
    object: &serde_json::Map<String, Value>,
    key: &str,
    what: &str,
) -> Result<Option<String>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(format!("{what} `{key}` was not a string or null")),
    }
}

fn bearer(key: &str) -> String {
    format!("Bearer {key}")
}

fn set_query_param(url: &mut reqwest::Url, name: &str, value: &str) {
    let existing: Vec<(String, String)> = url
        .query_pairs()
        .filter(|(key, _)| key != name)
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect();
    let mut pairs = url.query_pairs_mut();
    pairs.clear();
    pairs.extend_pairs(existing);
    pairs.append_pair(name, value);
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextItem {
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextOutput {
    pub content: Vec<TextItem>,
}

/// `WebSearchMcp.TextOutput`: `{ content: Array<{ type: "text", text: string }> }`.
fn decode_text_output(value: &Value) -> Result<TextOutput, String> {
    let object = as_object(value, "MCP text output")?;
    let content = object
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| "MCP text output `content` was not an array".to_string())?;
    let mut items = Vec::with_capacity(content.len());
    for item in content {
        let item = as_object(item, "MCP text output item")?;
        match item.get("type").and_then(Value::as_str) {
            Some("text") => {}
            _ => return Err("MCP text output item `type` was not \"text\"".to_string()),
        }
        let text = required_string(item, "text", "MCP text output item")?;
        items.push(TextItem { text });
    }
    Ok(TextOutput { content: items })
}

fn first_text(output: &TextOutput) -> Option<&str> {
    output
        .content
        .iter()
        .map(|item| item.text.as_str())
        .find(|text| !text.is_empty())
}

async fn post_and_read_json(
    client: &reqwest::Client,
    url: &str,
    body: &Value,
    headers: &[(&str, String)],
    accept: &str,
) -> Result<Value, WebSearchError> {
    let response = websearch_mcp::post_json(client, url, body, headers, accept)
        .send()
        .await
        .map_err(|error| WebSearchError::Message(error.to_string()))?;
    if !response.status().is_success() {
        return Err(websearch_mcp::status_error(&response));
    }
    let bytes = response
        .bytes()
        .await
        .map_err(|error| WebSearchError::Message(error.to_string()))?;
    serde_json::from_slice::<Value>(&bytes)
        .map_err(|error| WebSearchError::Message(error.to_string()))
}

// ---- Exa ------------------------------------------------------------------

async fn exa_execute(
    ctx: &ProviderContext,
    input: ProviderInput,
) -> Result<Vec<SearchResult>, WebSearchError> {
    let credential = ctx.credentials.resolve(EXA_ID, EXA_ENV);
    let mut url = reqwest::Url::parse(&ctx.endpoints.exa)
        .map_err(|error| WebSearchError::Message(error.to_string()))?;
    if let Some(Credential::Key(key)) = credential {
        set_query_param(&mut url, "exaApiKey", &key);
    }
    let result = websearch_mcp::call(
        &ctx.client,
        url.as_str(),
        "web_search_exa",
        json!({ "query": input.query, "numResults": 8 }),
        &[],
        ctx.timeout,
        decode_text_output,
    )
    .await?;
    let Some(result) = result else {
        return Ok(Vec::new());
    };
    match first_text(&result) {
        Some(text) => Ok(parse_exa_results(text)),
        None => Ok(Vec::new()),
    }
}

fn url_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^URL:\s*(.+)$").expect("valid regex"))
}

fn title_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^Title:\s*(.+)$").expect("valid regex"))
}

fn published_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^Published:\s*(.+)$").expect("valid regex"))
}

fn content_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)(?s)^(?:Highlights|Text):\s*\n?(.*)$").expect("valid regex"))
}

fn capture_trimmed(regex: &Regex, block: &str) -> Option<String> {
    regex.captures(block).map(|captures| captures[1].trim().to_string())
}

fn parse_exa_results(text: &str) -> Vec<SearchResult> {
    text.split("\n\n---\n\n")
        .filter_map(|block| {
            let url = capture_trimmed(url_regex(), block).filter(|url| !url.is_empty())?;
            let title = capture_trimmed(title_regex(), block)
                .filter(|title| !title.is_empty() && title != "N/A");
            let published = capture_trimmed(published_regex(), block)
                .filter(|published| !published.is_empty() && published != "N/A")
                .and_then(|published| date_parse(&published));
            let content = capture_trimmed(content_regex(), block).filter(|content| !content.is_empty());
            Some(SearchResult { url, title, content, published })
        })
        .collect()
}

// ---- Parallel -------------------------------------------------------------

struct ParallelItem {
    url: String,
    title: Option<String>,
    publish_date: Option<String>,
    excerpts: Vec<String>,
}

fn decode_parallel_output(value: &Value) -> Result<Vec<ParallelItem>, String> {
    let object = as_object(value, "Parallel output")?;
    // `McpOutput` spreads `WebSearchMcp.TextOutput.fields`, so those must
    // decode as well.
    decode_text_output(value)?;
    let structured = object
        .get("structuredContent")
        .and_then(Value::as_object)
        .ok_or_else(|| "Parallel output `structuredContent` was not an object".to_string())?;
    let results = structured
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| "Parallel output `results` was not an array".to_string())?;
    let mut items = Vec::with_capacity(results.len());
    for item in results {
        let item = as_object(item, "Parallel result")?;
        let url = required_string(item, "url", "Parallel result")?;
        let title = optional_nullable_string(item, "title", "Parallel result")?;
        let publish_date = optional_nullable_string(item, "publish_date", "Parallel result")?;
        let excerpts = item
            .get("excerpts")
            .and_then(Value::as_array)
            .ok_or_else(|| "Parallel result `excerpts` was not an array".to_string())?
            .iter()
            .map(|excerpt| {
                excerpt
                    .as_str()
                    .map(str::to_string)
                    .ok_or_else(|| "Parallel result excerpt was not a string".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        items.push(ParallelItem { url, title, publish_date, excerpts });
    }
    Ok(items)
}

async fn parallel_execute(
    ctx: &ProviderContext,
    input: ProviderInput,
) -> Result<Vec<SearchResult>, WebSearchError> {
    let credential = ctx.credentials.resolve(PARALLEL_ID, PARALLEL_ENV);
    let mut headers = vec![("User-Agent", ctx.app.useragent())];
    if let Some(Credential::Key(key)) = &credential {
        headers.push(("Authorization", bearer(key)));
    }
    let result = websearch_mcp::call(
        &ctx.client,
        &ctx.endpoints.parallel,
        "web_search",
        json!({ "objective": input.query, "search_queries": [input.query] }),
        &headers,
        ctx.timeout,
        decode_parallel_output,
    )
    .await?;
    let Some(items) = result else {
        return Ok(Vec::new());
    };
    Ok(items
        .into_iter()
        .map(|item| {
            let published = item
                .publish_date
                .filter(|date| !date.is_empty())
                .and_then(|date| date_parse(&date));
            let title = item.title.filter(|title| !title.is_empty());
            let content = if item.excerpts.is_empty() {
                None
            } else {
                Some(item.excerpts.join("\n\n"))
            };
            SearchResult { url: item.url, title, content, published }
        })
        .collect())
}

// ---- Tavily ---------------------------------------------------------------

fn decode_tavily_response(value: &Value) -> Result<Vec<SearchResult>, String> {
    let object = as_object(value, "Tavily response")?;
    let results = object
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| "Tavily response `results` was not an array".to_string())?;
    let mut items = Vec::with_capacity(results.len());
    for item in results {
        let item = as_object(item, "Tavily result")?;
        let title = required_string(item, "title", "Tavily result")?;
        let url = required_string(item, "url", "Tavily result")?;
        let content = required_string(item, "content", "Tavily result")?;
        items.push(SearchResult {
            url,
            title: Some(title),
            content: if content.is_empty() { None } else { Some(content) },
            published: None,
        });
    }
    Ok(items)
}

async fn tavily_execute(
    ctx: &ProviderContext,
    input: ProviderInput,
) -> Result<Vec<SearchResult>, WebSearchError> {
    let credential = ctx.credentials.resolve(TAVILY_ID, TAVILY_ENV);
    let mut headers = vec![
        ("User-Agent", ctx.app.useragent()),
        ("X-Client-Name", "opencode2".to_string()),
    ];
    match &credential {
        Some(Credential::Key(key)) => headers.push(("Authorization", bearer(key))),
        None => headers.push(("X-Tavily-Access-Mode", "keyless".to_string())),
    }
    let body = json!({
        "query": input.query,
        "search_depth": "basic",
        "chunks_per_source": 3,
        "max_results": 8,
    });
    websearch_mcp::with_timeout("Tavily web search", ctx.timeout, async {
        let value = post_and_read_json(&ctx.client, &ctx.endpoints.tavily, &body, &headers, "application/json").await?;
        decode_tavily_response(&value).map_err(WebSearchError::Message)
    })
    .await
}

// ---- Perplexity -----------------------------------------------------------

fn decode_perplexity_response(value: &Value) -> Result<Vec<SearchResult>, String> {
    let object = as_object(value, "Perplexity response")?;
    let results = object
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| "Perplexity response `results` was not an array".to_string())?;
    let mut items = Vec::with_capacity(results.len());
    for item in results {
        let item = as_object(item, "Perplexity result")?;
        let title = required_string(item, "title", "Perplexity result")?;
        let url = required_string(item, "url", "Perplexity result")?;
        let snippet = required_string(item, "snippet", "Perplexity result")?;
        let date = optional_nullable_string(item, "date", "Perplexity result")?;
        let published = date
            .filter(|date| !date.is_empty())
            .and_then(|date| date_parse(&date));
        items.push(SearchResult {
            url,
            title: Some(title),
            content: if snippet.is_empty() { None } else { Some(snippet) },
            published,
        });
    }
    Ok(items)
}

async fn perplexity_execute(
    ctx: &ProviderContext,
    input: ProviderInput,
) -> Result<Vec<SearchResult>, WebSearchError> {
    let credential = ctx.credentials.resolve(PERPLEXITY_ID, PERPLEXITY_ENV);
    if !credential.as_ref().map(Credential::is_key).unwrap_or(false) {
        return Err(WebSearchError::Message(
            "Connect Perplexity with an API key to use web search".to_string(),
        ));
    }
    let mut headers = vec![
        ("User-Agent", ctx.app.useragent()),
        ("X-Pplx-Integration", ctx.app.pplx_integration()),
    ];
    if let Some(Credential::Key(key)) = &credential {
        headers.push(("Authorization", bearer(key)));
    }
    let body = json!({ "query": input.query, "max_results": 8 });
    websearch_mcp::with_timeout("Perplexity web search", ctx.timeout, async {
        let value =
            post_and_read_json(&ctx.client, &ctx.endpoints.perplexity, &body, &headers, "application/json").await?;
        decode_perplexity_response(&value).map_err(WebSearchError::Message)
    })
    .await
}

// ---- Firecrawl ------------------------------------------------------------

fn decode_firecrawl_text(text: &str) -> Option<Vec<SearchResult>> {
    let value: Value = serde_json::from_str(text).ok()?;
    let data = value.as_object()?.get("data")?.as_object()?;
    let web = data.get("web")?.as_array()?;
    let mut items = Vec::with_capacity(web.len());
    for item in web {
        let item = item.as_object()?;
        let url = item.get("url")?.as_str()?.to_string();
        let title = optional_nullable_string(item, "title", "Firecrawl result").ok()?;
        let description = optional_nullable_string(item, "description", "Firecrawl result").ok()?;
        items.push(SearchResult {
            url,
            title: title.filter(|title| !title.is_empty()),
            content: description.filter(|description| !description.is_empty()),
            published: None,
        });
    }
    Some(items)
}

async fn firecrawl_execute(
    ctx: &ProviderContext,
    input: ProviderInput,
) -> Result<Vec<SearchResult>, WebSearchError> {
    let credential = ctx.credentials.resolve(FIRECRAWL_ID, FIRECRAWL_ENV);
    let mut headers = vec![("User-Agent", ctx.app.useragent())];
    if let Some(Credential::Key(key)) = &credential {
        headers.push(("Authorization", bearer(key)));
    }
    let result = websearch_mcp::call(
        &ctx.client,
        &ctx.endpoints.firecrawl,
        "firecrawl_search",
        json!({ "query": input.query, "limit": 8 }),
        &headers,
        ctx.timeout,
        decode_text_output,
    )
    .await?;
    let Some(result) = result else {
        return Ok(Vec::new());
    };
    Ok(first_text(&result)
        .and_then(decode_firecrawl_text)
        .unwrap_or_default())
}

// ---- TinyFish -------------------------------------------------------------

fn decode_tinyfish_text(text: &str) -> Option<Vec<SearchResult>> {
    let value: Value = serde_json::from_str(text).ok()?;
    let results = value.as_object()?.get("results")?.as_array()?;
    let mut items = Vec::with_capacity(results.len());
    for item in results {
        let item = item.as_object()?;
        let url = item.get("url")?.as_str()?.to_string();
        let title = item.get("title")?.as_str()?.to_string();
        let snippet = item.get("snippet")?.as_str()?.to_string();
        items.push(SearchResult {
            url,
            title: Some(title),
            content: if snippet.is_empty() { None } else { Some(snippet) },
            published: None,
        });
    }
    Some(items)
}

async fn tinyfish_initialize(
    ctx: &ProviderContext,
    headers: &[(&str, String)],
) -> Result<String, WebSearchError> {
    websearch_mcp::with_timeout("TinyFish initialize", ctx.timeout, async {
        let response = websearch_mcp::post_json(
            &ctx.client,
            &ctx.endpoints.tinyfish,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": { "name": "opencode", "version": "1.0" },
                },
            }),
            headers,
            DEFAULT_ACCEPT,
        )
        .send()
        .await
        .map_err(|error| WebSearchError::Message(error.to_string()))?;
        if !response.status().is_success() {
            return Err(websearch_mcp::status_error(&response));
        }
        let session = response
            .headers()
            .get("mcp-session-id")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        websearch_mcp::read_body(response, "initialize").await?;
        let Some(session) = session else {
            return Err(WebSearchError::Message(
                "TinyFish MCP initialize did not return an Mcp-Session-Id header".to_string(),
            ));
        };
        let mut notification_headers = headers.to_vec();
        notification_headers.push(("Mcp-Session-Id", session.clone()));
        let response = websearch_mcp::post_json(
            &ctx.client,
            &ctx.endpoints.tinyfish,
            &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            &notification_headers,
            DEFAULT_ACCEPT,
        )
        .send()
        .await
        .map_err(|error| WebSearchError::Message(error.to_string()))?;
        if !response.status().is_success() {
            return Err(websearch_mcp::status_error(&response));
        }
        Ok(session)
    })
    .await
}

async fn tinyfish_execute(
    ctx: &ProviderContext,
    input: ProviderInput,
) -> Result<Vec<SearchResult>, WebSearchError> {
    let credential = ctx.credentials.resolve(TINYFISH_ID, TINYFISH_ENV);
    let mut headers = vec![("User-Agent", ctx.app.useragent())];
    match &credential {
        Some(Credential::Key(key)) => headers.push(("X-API-Key", key.clone())),
        None => headers.push(("X-TinyFish-Access-Mode", "keyless".to_string())),
    }
    // Keyed requests are rejected without the `Mcp-Session-Id` returned by
    // `initialize`; keyless ones are not.
    let session = match &credential {
        Some(Credential::Key(_)) => Some(tinyfish_initialize(ctx, &headers).await?),
        None => None,
    };
    if let Some(session) = session {
        headers.push(("Mcp-Session-Id", session));
    }
    let result = websearch_mcp::call(
        &ctx.client,
        &ctx.endpoints.tinyfish,
        "search",
        json!({ "query": input.query }),
        &headers,
        ctx.timeout,
        decode_text_output,
    )
    .await?;
    let Some(result) = result else {
        return Ok(Vec::new());
    };
    Ok(first_text(&result)
        .and_then(decode_tinyfish_text)
        .unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::opencode::support::test_http::{serve, TestResponse};

    fn local_context(base: &str) -> ProviderContext {
        ProviderContext {
            credentials: Credentials::fixed(HashMap::new()),
            app: AppInfo { version: "test".to_string(), ..AppInfo::default() },
            endpoints: Endpoints {
                exa: format!("{base}/exa"),
                parallel: format!("{base}/parallel"),
                tavily: format!("{base}/tavily"),
                perplexity: format!("{base}/perplexity"),
                firecrawl: format!("{base}/firecrawl"),
                tinyfish: format!("{base}/tinyfish"),
            },
            ..ProviderContext::default()
        }
    }

    fn sse(result: Value) -> String {
        format!(
            "event: message\ndata: {}\n\n",
            json!({"jsonrpc": "2.0", "id": 1, "result": result})
        )
    }

    fn input(query: &str) -> ProviderInput {
        ProviderInput { query: query.to_string() }
    }

    #[test]
    fn useragent_and_perplexity_integration_follow_app_info() {
        let app = AppInfo::default();
        assert_eq!(app.useragent(), "opencode/unknown/unknown/opencode");
        assert_eq!(app.pplx_integration(), "opencode/unknown");
        let app = AppInfo { name: "opencode".into(), version: "test".into(), channel: "dev".into() };
        assert_eq!(app.useragent(), "opencode/dev/test/opencode");
        assert_eq!(app.pplx_integration(), "opencode/test");
    }

    #[test]
    fn builtin_providers_match_the_plugin_order_and_perplexity_requires_a_key() {
        let base = "http://127.0.0.1:1";
        let mut ctx = local_context(base);
        let ids = |ctx: &ProviderContext| {
            builtin_providers(ctx)
                .into_iter()
                .map(|provider| (provider.id, provider.name))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            ids(&ctx),
            vec![
                ("exa".into(), "Exa".into()),
                ("firecrawl".into(), "Firecrawl".into()),
                ("parallel".into(), "Parallel".into()),
                ("tavily".into(), "Tavily".into()),
                ("tinyfish".into(), "TinyFish".into()),
            ]
        );
        ctx.credentials = Credentials::fixed(HashMap::from([(
            "PERPLEXITY_API_KEY".to_string(),
            "perplexity-env-secret".to_string(),
        )]));
        assert!(ids(&ctx).iter().any(|(id, _)| id == "perplexity"));
        ctx.credentials = Credentials::fixed(HashMap::new()).with_key("perplexity", "");
        assert!(!ids(&ctx).iter().any(|(id, _)| id == "perplexity"));
        ctx.credentials = Credentials::fixed(HashMap::new()).with_key("perplexity", "stored");
        assert!(ids(&ctx).iter().any(|(id, _)| id == "perplexity"));
    }

    #[test]
    fn parses_exa_text_blocks() {
        let text = "Title: Effect\nURL: https://effect.website\nPublished: 2026-07-25T00:00:00.000Z\nAuthor: N/A\nHighlights:\nEffect documentation\n\n---\n\nURL: https://second.example\nTitle: N/A\nText:\n\nSecond body\n";
        assert_eq!(
            parse_exa_results(text),
            vec![
                SearchResult {
                    url: "https://effect.website".into(),
                    title: Some("Effect".into()),
                    content: Some("Effect documentation".into()),
                    published: Some(1_784_937_600_000),
                },
                SearchResult {
                    url: "https://second.example".into(),
                    title: None,
                    content: Some("Second body".into()),
                    published: None,
                },
            ]
        );
        // Blocks without a URL are dropped.
        assert!(parse_exa_results("Title: Nothing\n").is_empty());
    }

    #[tokio::test]
    async fn exa_calls_web_search_exa_with_key_and_parses_results() {
        let body = sse(json!({
            "content": [{
                "type": "text",
                "text": "Title: Effect\nURL: https://effect.website\nPublished: 2026-07-25T00:00:00.000Z\nAuthor: N/A\nHighlights:\nEffect documentation",
                "_meta": {"searchTime": 123}
            }]
        }));
        let response_body = body.clone();
        let server = serve(move |_| TestResponse::new(200, response_body.clone())).await;
        let mut ctx = local_context(&server.base);
        ctx.credentials = Credentials::fixed(HashMap::new()).with_key("exa", "exa secret");
        let provider = exa_provider(&ctx);
        let results = provider.execute(input("effect typescript")).await.unwrap();
        assert_eq!(
            results,
            vec![SearchResult {
                url: "https://effect.website".into(),
                title: Some("Effect".into()),
                content: Some("Effect documentation".into()),
                published: Some(1_784_937_600_000),
            }]
        );
        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        let request = &requests[0];
        assert_eq!(request.path, "/exa?exaApiKey=exa+secret");
        assert_eq!(
            request.json(),
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "web_search_exa",
                    "arguments": {"query": "effect typescript", "numResults": 8}
                }
            })
        );
        assert_eq!(request.header("accept"), Some("application/json, text/event-stream"));
        assert_eq!(request.header("content-type"), Some("application/json"));
    }

    #[tokio::test]
    async fn exa_without_key_uses_the_bare_endpoint() {
        let body = sse(json!({"content": [{"type": "text", "text": "URL: https://effect.website"}]}));
        let response_body = body.clone();
        let server = serve(move |_| TestResponse::new(200, response_body.clone())).await;
        let ctx = local_context(&server.base);
        let results = exa_provider(&ctx).execute(input("q")).await.unwrap();
        assert_eq!(results[0].url, "https://effect.website");
        assert_eq!(server.requests.lock().unwrap()[0].path, "/exa");
    }

    #[tokio::test]
    async fn mcp_tool_errors_report_their_message() {
        let body = sse(json!({
            "isError": true,
            "content": [{"type": "text", "text": "You've hit the free MCP rate limit."}]
        }));
        let response_body = body.clone();
        let server = serve(move |_| TestResponse::new(200, response_body.clone())).await;
        let ctx = local_context(&server.base);
        let error = exa_provider(&ctx).execute(input("q")).await.unwrap_err();
        assert_eq!(error, WebSearchError::Tool { message: "You've hit the free MCP rate limit.".into() });
    }

    #[tokio::test]
    async fn parallel_keeps_credentials_in_the_authorization_header() {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "content": [{"type": "text", "text": "search results"}],
                "structuredContent": {
                    "search_id": "search_1",
                    "results": [{
                        "url": "https://effect.website",
                        "title": "Effect",
                        "publish_date": null,
                        "excerpts": ["Effect documentation"]
                    }],
                    "warnings": null,
                    "usage": [{"name": "sku_search", "count": 1}],
                    "session_id": "ses_parallel"
                }
            }
        })
        .to_string();
        let response_body = body.clone();
        let server = serve(move |_| TestResponse::new(200, response_body.clone())).await;
        let mut ctx = local_context(&server.base);
        ctx.credentials = Credentials::fixed(HashMap::new()).with_key("parallel", "parallel-secret");
        let results = parallel_provider(&ctx).execute(input("effect layers")).await.unwrap();
        assert_eq!(
            results,
            vec![SearchResult {
                url: "https://effect.website".into(),
                title: Some("Effect".into()),
                content: Some("Effect documentation".into()),
                published: None,
            }]
        );
        let requests = server.requests.lock().unwrap();
        let request = &requests[0];
        assert_eq!(request.path, "/parallel");
        assert_eq!(request.header("authorization"), Some("Bearer parallel-secret"));
        assert_eq!(request.header("user-agent"), Some("opencode/unknown/test/opencode"));
        assert_eq!(
            request.json(),
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "web_search",
                    "arguments": {"objective": "effect layers", "search_queries": ["effect layers"]}
                }
            })
        );
    }

    #[tokio::test]
    async fn parallel_joins_excerpts_and_parses_publish_dates() {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "content": [{"type": "text", "text": "search results"}],
                "structuredContent": {
                    "results": [{
                        "url": "https://effect.website",
                        "title": "Effect",
                        "publish_date": "2026-07-25",
                        "excerpts": ["one", "two"]
                    }, {
                        "url": "https://docs.example",
                        "excerpts": []
                    }]
                }
            }
        })
        .to_string();
        let response_body = body.clone();
        let server = serve(move |_| TestResponse::new(200, response_body.clone())).await;
        let ctx = local_context(&server.base);
        let results = parallel_provider(&ctx).execute(input("q")).await.unwrap();
        assert_eq!(results[0].content.as_deref(), Some("one\n\ntwo"));
        assert_eq!(results[0].published, Some(1_784_937_600_000));
        assert_eq!(results[1].title, None);
        assert_eq!(results[1].content, None);
    }

    #[tokio::test]
    async fn tavily_supports_keyless_and_keyed_search() {
        let body = json!({
            "query": "effect typescript",
            "results": [{
                "url": "https://effect.website",
                "title": "Effect",
                "content": "Effect documentation",
                "score": 0.99
            }]
        })
        .to_string();
        let response_body = body.clone();
        let server = serve(move |_| TestResponse::new(200, response_body.clone())).await;
        let ctx = local_context(&server.base);
        let provider = tavily_provider(&ctx);
        let results = provider.execute(input("effect typescript")).await.unwrap();
        assert_eq!(
            results,
            vec![SearchResult {
                url: "https://effect.website".into(),
                title: Some("Effect".into()),
                content: Some("Effect documentation".into()),
                published: None,
            }]
        );
        {
            let requests = server.requests.lock().unwrap();
            let request = &requests[0];
            assert_eq!(request.path, "/tavily");
            assert_eq!(request.header("x-client-name"), Some("opencode2"));
            assert_eq!(request.header("x-tavily-access-mode"), Some("keyless"));
            assert_eq!(request.header("authorization"), None);
            assert_eq!(
                request.json(),
                json!({
                    "query": "effect typescript",
                    "search_depth": "basic",
                    "chunks_per_source": 3,
                    "max_results": 8
                })
            );
        }
        let mut ctx = ctx;
        ctx.credentials = Credentials::fixed(HashMap::new()).with_key("tavily", "tavily-secret");
        tavily_provider(&ctx).execute(input("effect typescript")).await.unwrap();
        let requests = server.requests.lock().unwrap();
        let request = &requests[1];
        assert_eq!(request.header("authorization"), Some("Bearer tavily-secret"));
        assert_eq!(request.header("x-tavily-access-mode"), None);
    }

    #[tokio::test]
    async fn perplexity_requires_a_key_and_reports_search_results() {
        let body = json!({
            "id": "search_1",
            "results": [{
                "url": "https://effect.website",
                "title": "Effect",
                "snippet": "Effect documentation",
                "date": "2026-07-25",
                "last_updated": "2026-07-26"
            }, {
                "url": "https://effect.website/docs",
                "title": "Effect Docs",
                "snippet": "Getting started",
                "last_updated": "2026-07-26"
            }]
        })
        .to_string();
        let response_body = body.clone();
        let server = serve(move |_| TestResponse::new(200, response_body.clone())).await;
        let ctx = local_context(&server.base);
        let error = perplexity_provider(&ctx).execute(input("q")).await.unwrap_err();
        assert_eq!(
            error,
            WebSearchError::Message("Connect Perplexity with an API key to use web search".into())
        );
        assert!(server.requests.lock().unwrap().is_empty());

        let mut ctx = ctx;
        ctx.credentials = Credentials::fixed(HashMap::new()).with_key("perplexity", "perplexity-secret");
        let results = perplexity_provider(&ctx).execute(input("effect typescript")).await.unwrap();
        assert_eq!(
            results,
            vec![
                SearchResult {
                    url: "https://effect.website".into(),
                    title: Some("Effect".into()),
                    content: Some("Effect documentation".into()),
                    published: Some(1_784_937_600_000),
                },
                SearchResult {
                    url: "https://effect.website/docs".into(),
                    title: Some("Effect Docs".into()),
                    content: Some("Getting started".into()),
                    published: None,
                },
            ]
        );
        let requests = server.requests.lock().unwrap();
        let request = &requests[0];
        assert_eq!(request.path, "/perplexity");
        assert_eq!(request.header("authorization"), Some("Bearer perplexity-secret"));
        assert_eq!(request.header("x-pplx-integration"), Some("opencode/test"));
        assert_eq!(
            request.json(),
            json!({"query": "effect typescript", "max_results": 8})
        );
    }

    #[tokio::test]
    async fn firecrawl_reads_its_text_json_payload() {
        let text = json!({
            "data": {"web": [{
                "url": "https://effect.website",
                "title": "Effect",
                "description": "Effect documentation"
            }]}
        })
        .to_string();
        let body = sse(json!({"content": [{"type": "text", "text": text}]}));
        let response_body = body.clone();
        let server = serve(move |_| TestResponse::new(200, response_body.clone())).await;
        let mut ctx = local_context(&server.base);
        ctx.credentials = Credentials::fixed(HashMap::new()).with_key("firecrawl", "firecrawl-secret");
        let results = firecrawl_provider(&ctx).execute(input("effect")).await.unwrap();
        assert_eq!(
            results,
            vec![SearchResult {
                url: "https://effect.website".into(),
                title: Some("Effect".into()),
                content: Some("Effect documentation".into()),
                published: None,
            }]
        );
        let requests = server.requests.lock().unwrap();
        let request = &requests[0];
        assert_eq!(request.header("authorization"), Some("Bearer firecrawl-secret"));
        assert_eq!(
            request.json()["params"],
            json!({"name": "firecrawl_search", "arguments": {"query": "effect", "limit": 8}})
        );
    }

    #[tokio::test]
    async fn tinyfish_supports_keyless_and_keyed_mcp_session_initialization() {
        let text = json!({
            "query": "effect typescript",
            "results": [{
                "position": 1,
                "site_name": "effect.website",
                "snippet": "Effect documentation",
                "title": "Effect",
                "url": "https://effect.website"
            }],
            "total_results": 1,
            "page": 0
        })
        .to_string();
        let body = sse(json!({"content": [{"type": "text", "text": text}]}));
        let response_body = body.clone();
        let server = serve(move |request| {
            if request.json().get("method").and_then(Value::as_str) == Some("initialize") {
                TestResponse::new(200, response_body.clone()).header("mcp-session-id", "ses_tinyfish")
            } else {
                TestResponse::new(200, response_body.clone())
            }
        })
        .await;
        let ctx = local_context(&server.base);
        let results = tinyfish_provider(&ctx).execute(input("effect typescript")).await.unwrap();
        assert_eq!(
            results,
            vec![SearchResult {
                url: "https://effect.website".into(),
                title: Some("Effect".into()),
                content: Some("Effect documentation".into()),
                published: None,
            }]
        );
        {
            let requests = server.requests.lock().unwrap();
            assert_eq!(requests.len(), 1);
            let request = &requests[0];
            assert_eq!(request.header("x-tinyfish-access-mode"), Some("keyless"));
            assert_eq!(request.header("authorization"), None);
            assert_eq!(
                request.json(),
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "search", "arguments": {"query": "effect typescript"}}
                })
            );
        }

        let mut ctx = ctx;
        ctx.credentials = Credentials::fixed(HashMap::new()).with_key("tinyfish", "tinyfish-secret");
        tinyfish_provider(&ctx).execute(input("effect typescript")).await.unwrap();
        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 4);
        assert_eq!(requests[1].json()["method"], "initialize");
        assert_eq!(
            requests[1].json()["params"],
            json!({
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "opencode", "version": "1.0"}
            })
        );
        assert_eq!(requests[1].header("x-api-key"), Some("tinyfish-secret"));
        assert_eq!(requests[2].json()["method"], "notifications/initialized");
        assert_eq!(requests[2].header("mcp-session-id"), Some("ses_tinyfish"));
        assert_eq!(requests[3].json()["method"], "tools/call");
        assert_eq!(requests[3].header("x-api-key"), Some("tinyfish-secret"));
        assert_eq!(requests[3].header("mcp-session-id"), Some("ses_tinyfish"));
        assert_eq!(requests[3].header("x-tinyfish-access-mode"), None);
    }

    #[tokio::test]
    async fn tinyfish_initialize_requires_the_session_header() {
        let server = serve(|_| TestResponse::new(200, "{}")).await;
        let mut ctx = local_context(&server.base);
        ctx.credentials = Credentials::fixed(HashMap::new()).with_key("tinyfish", "tinyfish-secret");
        let error = tinyfish_provider(&ctx).execute(input("q")).await.unwrap_err();
        assert_eq!(
            error,
            WebSearchError::Message(
                "TinyFish MCP initialize did not return an Mcp-Session-Id header".into()
            )
        );
    }

    #[tokio::test]
    async fn http_status_errors_keep_status_and_retry_after() {
        let server = serve(|request| {
            if request.path == "/exa" {
                TestResponse::new(429, "Rate limited").header("Retry-After", "120")
            } else {
                TestResponse::new(402, "payment required")
            }
        })
        .await;
        let ctx = local_context(&server.base);
        let error = exa_provider(&ctx).execute(input("q")).await.unwrap_err();
        assert_eq!(
            error,
            WebSearchError::Http { status: 429, retry_after: Some("120".into()) }
        );
        let error = tavily_provider(&ctx).execute(input("q")).await.unwrap_err();
        assert_eq!(
            error,
            WebSearchError::Http { status: 402, retry_after: None }
        );
    }

    #[tokio::test]
    async fn oversized_mcp_bodies_are_rejected() {
        let big = vec![b'x'; websearch_mcp::MAX_RESPONSE_BYTES + 1];
        let server = serve(move |_| TestResponse::new(200, big.clone())).await;
        let ctx = local_context(&server.base);
        let error = exa_provider(&ctx).execute(input("q")).await.unwrap_err();
        assert_eq!(
            error,
            WebSearchError::Message(format!(
                "web_search_exa response exceeded {} bytes",
                websearch_mcp::MAX_RESPONSE_BYTES
            ))
        );
    }

    #[tokio::test]
    async fn request_timeouts_report_the_label() {
        let server = serve(|_| {
            TestResponse::new(200, "{}").delay(Duration::from_secs(5))
        })
        .await;
        let mut ctx = local_context(&server.base);
        ctx.timeout = Duration::from_millis(100);
        let error = exa_provider(&ctx).execute(input("q")).await.unwrap_err();
        assert_eq!(error, WebSearchError::Message("web_search_exa request timed out".into()));
        let error = tavily_provider(&ctx).execute(input("q")).await.unwrap_err();
        assert_eq!(error, WebSearchError::Message("Tavily web search request timed out".into()));
        let error = perplexity_provider(&ctx).execute(input("q")).await.unwrap_err();
        assert_eq!(
            error,
            WebSearchError::Message("Connect Perplexity with an API key to use web search".into())
        );
        ctx.credentials = Credentials::fixed(HashMap::new()).with_key("perplexity", "key");
        let error = perplexity_provider(&ctx).execute(input("q")).await.unwrap_err();
        assert_eq!(
            error,
            WebSearchError::Message("Perplexity web search request timed out".into())
        );
    }

    #[tokio::test]
    async fn json_rpc_errors_and_missing_results_are_reported() {
        let body = format!(
            "event: message\ndata: {}\n\n",
            json!({"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "quota exceeded"}})
        );
        let response_body = body.clone();
        let server = serve(move |_| TestResponse::new(200, response_body.clone())).await;
        let ctx = local_context(&server.base);
        let error = exa_provider(&ctx).execute(input("q")).await.unwrap_err();
        assert_eq!(error, WebSearchError::Message("quota exceeded".into()));

        let server = serve(|_| TestResponse::new(200, "no response here")).await;
        let ctx = local_context(&server.base);
        assert_eq!(exa_provider(&ctx).execute(input("q")).await.unwrap(), Vec::new());
    }

    #[test]
    fn decoders_reject_wrong_shapes() {
        assert!(decode_text_output(&json!({"content": [{"type": "image", "text": "x"}]})).is_err());
        assert!(decode_text_output(&json!({"content": [{"type": "text", "text": 1}]})).is_err());
        assert!(decode_text_output(&json!({})).is_err());
        assert!(decode_parallel_output(&json!({"content": []})).is_err());
        assert!(decode_tavily_response(&json!({"results": [{"title": "t", "url": "u"}]})).is_err());
        assert!(decode_perplexity_response(&json!({"results": [{"title": "t", "url": "u"}]})).is_err());
        assert!(decode_firecrawl_text("not json").is_none());
        assert!(decode_firecrawl_text("{\"data\":{\"web\":[{\"title\":\"x\"}]}}").is_none());
        assert!(decode_tinyfish_text("{\"results\":[{\"url\":\"u\"}]}").is_none());
    }
}
