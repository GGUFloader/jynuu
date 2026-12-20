//! Port of OpenCode `websearch.ts` (the `WebSearch` service).
//!
//! Holds the registered providers, the persisted provider selection (OpenCode
//! stores it in KV under `websearch:provider`; this port keeps it in memory),
//! per-session provider affinity, cooldowns and the random-provider failover
//! loop. The interactive consent form lives in the tool (`websearch.rs`), the
//! built-in HTTP providers in `websearch_providers.rs`.

use super::websearch_mcp::WebSearchError;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;

pub const PROVIDER_KEY: &str = "websearch:provider";
pub const QUOTA_COOLDOWN_MS: i64 = 15 * 60_000;

/// `WebSearch.Selection`: a provider id, `"random"`, or `false` (disabled).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selection {
    Id(String),
    Random,
    Disabled,
}

impl Selection {
    /// `Schema.decodeUnknownOption(Selection)`.
    pub fn from_value(value: &Value) -> Option<Self> {
        match value {
            Value::String(text) if text == "random" => Some(Self::Random),
            Value::String(id) => Some(Self::Id(id.clone())),
            Value::Bool(false) => Some(Self::Disabled),
            _ => None,
        }
    }

    pub fn to_value(&self) -> Value {
        match self {
            Self::Id(id) => Value::String(id.clone()),
            Self::Random => Value::String("random".to_string()),
            Self::Disabled => Value::Bool(false),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    pub url: String,
    pub title: Option<String>,
    pub content: Option<String>,
    /// `time.published`: publication time in milliseconds since the Unix epoch.
    pub published: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderInput {
    pub query: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderInfo {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WebSearchResponse {
    pub provider_id: String,
    pub results: Vec<SearchResult>,
}

pub type ProviderFuture = Pin<
    Box<dyn Future<Output = Result<Vec<SearchResult>, WebSearchError>> + Send + 'static>,
>;

type ExecuteFn = Arc<dyn Fn(ProviderInput) -> ProviderFuture + Send + Sync>;

/// `ProviderImplementation`: a provider plus its executor.
#[derive(Clone)]
pub struct ProviderImplementation {
    pub id: String,
    pub name: String,
    execute: ExecuteFn,
}

impl ProviderImplementation {
    pub fn from_fn<F, Fut>(id: impl Into<String>, name: impl Into<String>, execute: F) -> Self
    where
        F: Fn(ProviderInput) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Vec<SearchResult>, WebSearchError>> + Send + 'static,
    {
        Self {
            id: id.into(),
            name: name.into(),
            execute: Arc::new(move |input| Box::pin(execute(input))),
        }
    }

    pub async fn execute(&self, input: ProviderInput) -> Result<Vec<SearchResult>, WebSearchError> {
        (self.execute)(input).await
    }
}

/// The service error union: `ProviderRequired`, `ProviderNotFound`,
/// `Disabled`, `Request`.
#[derive(Debug, Clone, PartialEq)]
pub enum QueryError {
    ProviderRequired,
    ProviderNotFound { provider_id: String },
    Disabled,
    Request { provider_id: String, cause: WebSearchError },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryInput {
    pub query: String,
    pub provider_id: Option<String>,
}

impl QueryInput {
    pub fn new(query: impl Into<String>) -> Self {
        Self { query: query.into(), provider_id: None }
    }
}

pub struct QueryOptions<'a> {
    pub session_id: Option<String>,
    pub on_provider: Option<&'a (dyn Fn(&ProviderInfo) + Send + Sync)>,
}

impl Default for QueryOptions<'_> {
    fn default() -> Self {
        Self { session_id: None, on_provider: None }
    }
}

#[derive(Debug, Clone)]
struct Cooldown {
    until: i64,
    error: RequestFailure,
}

#[derive(Debug, Clone)]
struct RequestFailure {
    provider_id: String,
    cause: WebSearchError,
}

impl RequestFailure {
    fn into_error(self) -> QueryError {
        QueryError::Request { provider_id: self.provider_id, cause: self.cause }
    }
}

#[derive(Debug, Clone, Default)]
struct Affinity {
    provider: Option<String>,
}

struct ServiceState {
    providers: Vec<ProviderImplementation>,
    /// Selection set by configuration (`editor.default.set`), above the
    /// persisted selection.
    selection: Option<Selection>,
    /// The persisted selection (`websearch:provider` in OpenCode's KV).
    stored: Option<Value>,
    cooldowns: HashMap<String, Cooldown>,
    /// Per-session provider affinity. `None` is the location-level cell.
    preferred: HashMap<Option<String>, Affinity>,
}

pub type ClockFn = Arc<dyn Fn() -> i64 + Send + Sync>;

fn system_clock() -> ClockFn {
    Arc::new(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_millis() as i64)
            .unwrap_or(0)
    })
}

pub struct WebSearchService {
    state: Mutex<ServiceState>,
    clock: ClockFn,
}

impl Default for WebSearchService {
    fn default() -> Self {
        Self::new()
    }
}

impl WebSearchService {
    pub fn new() -> Self {
        Self::with_clock(system_clock())
    }

    pub fn with_clock(clock: ClockFn) -> Self {
        Self::with_clock_and_providers(clock, Vec::new())
    }

    pub fn with_providers(providers: Vec<ProviderImplementation>) -> Self {
        Self::with_clock_and_providers(system_clock(), providers)
    }

    pub fn with_clock_and_providers(clock: ClockFn, providers: Vec<ProviderImplementation>) -> Self {
        Self {
            state: Mutex::new(ServiceState {
                providers,
                selection: None,
                stored: None,
                cooldowns: HashMap::new(),
                preferred: HashMap::new(),
            }),
            clock,
        }
    }

    fn now(&self) -> i64 {
        (self.clock)()
    }

    /// `editor.add`: replaces a provider with the same id in place.
    pub async fn add_provider(&self, provider: ProviderImplementation) {
        let mut state = self.state.lock().await;
        match state.providers.iter_mut().find(|existing| existing.id == provider.id) {
            Some(existing) => *existing = provider,
            None => state.providers.push(provider),
        }
    }

    pub async fn remove_provider(&self, id: &str) {
        let mut state = self.state.lock().await;
        state.providers.retain(|provider| provider.id != id);
    }

    /// `editor.default.set`: configuration above the persisted selection.
    pub async fn set_default_selection(&self, selection: Option<Selection>) {
        self.state.lock().await.selection = selection;
    }

    /// `select`: persists the selection (`kv.set(ProviderKey, selection)`).
    pub async fn select(&self, selection: Selection) {
        self.state.lock().await.stored = Some(selection.to_value());
    }

    /// The persisted selection as stored in KV.
    pub async fn stored_selection(&self) -> Option<Value> {
        self.state.lock().await.stored.clone()
    }

    /// Test/configuration hook equivalent to `kv.set(ProviderKey, value)`.
    pub async fn set_stored_selection(&self, value: Value) {
        self.state.lock().await.stored = Some(value);
    }

    /// `SessionEvent.Deleted` / `SessionEvent.Moved`: forget the affinity cell.
    pub async fn forget_session(&self, session_id: &str) {
        self.state
            .lock()
            .await
            .preferred
            .remove(&Some(session_id.to_string()));
    }

    async fn selection(&self) -> Option<Selection> {
        selection_from_state(&mut *self.state.lock().await)
    }

    pub async fn available(&self) -> bool {
        let empty = {
            let state = self.state.lock().await;
            state.providers.is_empty()
        };
        if empty {
            return false;
        }
        self.selection().await != Some(Selection::Disabled)
    }

    /// Providers sorted by name (`localeCompare`).
    pub async fn providers(&self) -> Vec<ProviderInfo> {
        let state = self.state.lock().await;
        let mut providers: Vec<ProviderInfo> = state
            .providers
            .iter()
            .map(|provider| ProviderInfo { id: provider.id.clone(), name: provider.name.clone() })
            .collect();
        providers.sort_by(|a, b| a.name.cmp(&b.name));
        providers
    }

    /// `default()`: the provider a query without an explicit provider would
    /// use. `Disabled` when web search was turned off.
    pub async fn default(&self) -> Result<Option<ProviderInfo>, QueryError> {
        let choice = self.selection().await;
        let provider = self.default_provider(choice).await?;
        Ok(provider.map(|provider| ProviderInfo { id: provider.id, name: provider.name }))
    }

    async fn default_provider(
        &self,
        choice: Option<Selection>,
    ) -> Result<Option<ProviderImplementation>, QueryError> {
        let state = self.state.lock().await;
        match choice {
            Some(Selection::Disabled) => Err(QueryError::Disabled),
            Some(Selection::Random) => {
                // Inspection must not select a provider or reopen consent when
                // every provider is cooling down.
                let active = state
                    .preferred
                    .get(&None)
                    .and_then(|affinity| affinity.provider.clone());
                if let Some(active) = active {
                    if let Some(provider) = state.providers.iter().find(|provider| provider.id == active) {
                        return Ok(Some(provider.clone()));
                    }
                }
                Ok(state.providers.first().cloned())
            }
            Some(Selection::Id(id)) => Ok(state.providers.iter().find(|provider| provider.id == id).cloned()),
            None => Ok(None),
        }
    }

    /// `query`: resolve the provider, run it, and for random selection fail
    /// over on rate limits, quotas and MCP tool errors.
    pub async fn query(
        &self,
        input: QueryInput,
        options: QueryOptions<'_>,
    ) -> Result<WebSearchResponse, QueryError> {
        let choice = if input.provider_id.is_some() { None } else { self.selection().await };
        let mut provider = if let Some(provider_id) = &input.provider_id {
            let state = self.state.lock().await;
            state
                .providers
                .iter()
                .find(|provider| &provider.id == provider_id)
                .cloned()
                .ok_or_else(|| QueryError::ProviderNotFound { provider_id: provider_id.clone() })?
        } else {
            self.default_provider(choice.clone())
                .await?
                .ok_or(QueryError::ProviderRequired)?
        };
        let affinity_key = options.session_id.clone();
        if choice == Some(Selection::Random) {
            let now = self.now();
            let mut state = self.state.lock().await;
            let mut affinity = state.preferred.get(&affinity_key).cloned().unwrap_or_default();
            if let Some(picked) = random_provider(&mut state, &mut affinity, now, None) {
                provider = picked;
            }
            state.preferred.insert(affinity_key.clone(), affinity);
        }
        let mut attempted: HashSet<String> = HashSet::new();
        loop {
            if let Some(on_provider) = options.on_provider {
                on_provider(&ProviderInfo { id: provider.id.clone(), name: provider.name.clone() });
            }
            let now = self.now();
            let existing = if choice == Some(Selection::Random) {
                self.state.lock().await.cooldowns.get(&provider.id).cloned()
            } else {
                None
            };
            let mut active_cooldown = existing;
            let execute = match &active_cooldown {
                None => true,
                Some(cooldown) => cooldown.until <= now,
            };
            if execute {
                attempted.insert(provider.id.clone());
                let result = provider
                    .execute(ProviderInput { query: input.query.clone() })
                    .await;
                match result {
                    Ok(results) => {
                        return Ok(WebSearchResponse {
                            provider_id: provider.id.clone(),
                            results,
                        });
                    }
                    Err(cause) => {
                        let failure = RequestFailure { provider_id: provider.id.clone(), cause };
                        let now = self.now();
                        let until = if choice == Some(Selection::Random) {
                            failover_until(&failure.cause, now)
                        } else {
                            None
                        };
                        let Some(until) = until else {
                            return Err(failure.into_error());
                        };
                        let next_cooldown = Cooldown { until, error: failure };
                        self.state
                            .lock()
                            .await
                            .cooldowns
                            .insert(provider.id.clone(), next_cooldown.clone());
                        active_cooldown = Some(next_cooldown);
                    }
                }
            }
            let now = self.now();
            let next = {
                let mut state = self.state.lock().await;
                let mut affinity = state.preferred.get(&affinity_key).cloned().unwrap_or_default();
                let picked = random_provider(&mut state, &mut affinity, now, Some(&attempted));
                if choice == Some(Selection::Random) {
                    state.preferred.insert(affinity_key.clone(), affinity);
                }
                picked
            };
            match next {
                Some(picked) => provider = picked,
                None => {
                    let error = active_cooldown
                        .expect("a cooldown is recorded before another provider is picked")
                        .error;
                    return Err(error.into_error());
                }
            }
        }
    }
}

fn selection_from_state(state: &mut ServiceState) -> Option<Selection> {
    if let Some(selection) = &state.selection {
        let usable = match selection {
            Selection::Disabled | Selection::Random => true,
            Selection::Id(id) => state.providers.iter().any(|provider| &provider.id == id),
        };
        if usable {
            return Some(selection.clone());
        }
    }
    let stored = state.stored.clone()?;
    match Selection::from_value(&stored) {
        Some(decoded) => Some(decoded),
        None => {
            state.stored = None;
            None
        }
    }
}

fn random_provider(
    state: &mut ServiceState,
    affinity: &mut Affinity,
    now: i64,
    attempted: Option<&HashSet<String>>,
) -> Option<ProviderImplementation> {
    let provider_ids: HashSet<String> = state.providers.iter().map(|p| p.id.clone()).collect();
    state
        .cooldowns
        .retain(|id, cooldown| cooldown.until > now && provider_ids.contains(id));
    let is_attempted = |id: &str| attempted.map(|set| set.contains(id)).unwrap_or(false);
    if let Some(current_id) = &affinity.provider {
        if let Some(current) = state.providers.iter().find(|provider| &provider.id == current_id) {
            if !state.cooldowns.contains_key(&current.id) && !is_attempted(&current.id) {
                return Some(current.clone());
            }
        }
    }
    let available: Vec<ProviderImplementation> = state
        .providers
        .iter()
        .filter(|provider| !state.cooldowns.contains_key(&provider.id) && !is_attempted(&provider.id))
        .cloned()
        .collect();
    if available.is_empty() {
        return None;
    }
    let index = ((random_fraction() * available.len() as f64).floor() as usize).min(available.len() - 1);
    let provider = available[index].clone();
    affinity.provider = Some(provider.id.clone());
    Some(provider)
}

/// `Math.random()`: a uniform-enough fraction in `[0, 1)`.
fn random_fraction() -> f64 {
    use std::hash::{Hash, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0)
        .hash(&mut hasher);
    COUNTER.fetch_add(1, Ordering::Relaxed).hash(&mut hasher);
    ((hasher.finish() >> 11) as f64) / ((1u64 << 53) as f64)
}

/// `failoverUntil`: rate limits, used-up quotas and provider-reported errors
/// move a random search to another provider; auth failures stay visible.
pub fn failover_until(cause: &WebSearchError, now: i64) -> Option<i64> {
    match cause {
        WebSearchError::Tool { .. } => Some(now + QUOTA_COOLDOWN_MS),
        WebSearchError::Http { status, retry_after } => {
            if *status == 429 {
                Some(now + cooldown_millis(retry_after.as_deref(), now))
            } else if *status == 402 || *status == 432 {
                Some(now + QUOTA_COOLDOWN_MS)
            } else {
                None
            }
        }
        WebSearchError::Message(_) => None,
    }
}

/// `cooldownMillis`: numeric seconds, HTTP date, or a 60 second default.
pub fn cooldown_millis(value: Option<&str>, now: i64) -> i64 {
    const DEFAULT: i64 = 60_000;
    let Some(value) = value else {
        return DEFAULT;
    };
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return DEFAULT;
    }
    if let Ok(seconds) = trimmed.parse::<f64>() {
        if seconds.is_finite() {
            return if seconds >= 0.0 { (seconds * 1000.0) as i64 } else { DEFAULT };
        }
    }
    match date_parse(value) {
        Some(date) => (date - now).max(0),
        None => DEFAULT,
    }
}

/// `Date.parse` for the date formats search providers and HTTP `Retry-After`
/// headers use: ISO 8601 (date-only forms are UTC; offset-less date-times are
/// local time), and RFC 2822 / HTTP dates.
pub fn date_parse(value: &str) -> Option<i64> {
    let text = value.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(datetime) = chrono::DateTime::parse_from_rfc3339(text) {
        return Some(datetime.timestamp_millis());
    }
    if let Ok(datetime) = chrono::DateTime::parse_from_rfc2822(text) {
        return Some(datetime.timestamp_millis());
    }
    if let Ok(date) = chrono::NaiveDate::parse_from_str(text, "%Y-%m-%d") {
        return Some(date.and_hms_opt(0, 0, 0)?.and_utc().timestamp_millis());
    }
    for format in ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%d %H:%M:%S%.f"] {
        if let Ok(naive) = chrono::NaiveDateTime::parse_from_str(text, format) {
            use chrono::TimeZone;
            if let Some(local) = chrono::Local.from_local_datetime(&naive).earliest() {
                return Some(local.timestamp_millis());
            }
            return Some(naive.and_utc().timestamp_millis());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI64, Ordering};

    fn test_clock(start: i64) -> (ClockFn, Arc<AtomicI64>) {
        let now = Arc::new(AtomicI64::new(start));
        let handle = now.clone();
        (Arc::new(move || handle.load(Ordering::SeqCst)), now)
    }

    fn provider(
        id: &str,
        name: &str,
        calls: Arc<Mutex<Vec<ProviderInput>>>,
        failure: Arc<Mutex<Option<WebSearchError>>>,
    ) -> ProviderImplementation {
        let id = id.to_string();
        ProviderImplementation::from_fn(id.clone(), name.to_string(), move |input| {
            let id = id.clone();
            let calls = calls.clone();
            let failure = failure.clone();
            async move {
                calls.lock().await.push(input.clone());
                if let Some(cause) = failure.lock().await.clone() {
                    return Err(cause);
                }
                Ok(vec![SearchResult {
                    url: format!("https://{id}.example.com"),
                    title: Some(input.query.clone()),
                    content: Some(format!("{id}: {}", input.query)),
                    published: None,
                }])
            }
        })
    }

    struct Fixture {
        service: WebSearchService,
        now: Arc<AtomicI64>,
    }

    impl Fixture {
        fn new() -> Self {
            let (clock, now) = test_clock(1_000_000);
            Self { service: WebSearchService::with_clock(clock), now }
        }

        async fn register(
            &self,
            id: &str,
        ) -> (Arc<Mutex<Vec<ProviderInput>>>, Arc<Mutex<Option<WebSearchError>>>) {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let failure = Arc::new(Mutex::new(None));
            self.service
                .add_provider(provider(id, &id.to_uppercase(), calls.clone(), failure.clone()))
                .await;
            (calls, failure)
        }

        fn advance(&self, millis: i64) {
            self.now.fetch_add(millis, Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn executes_an_explicit_provider_without_changing_the_default() {
        let fixture = Fixture::new();
        let (exa_calls, _) = fixture.register("exa").await;
        let (parallel_calls, _) = fixture.register("parallel").await;
        let response = fixture
            .service
            .query(
                QueryInput { query: "effect".into(), provider_id: Some("parallel".into()) },
                QueryOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(response.provider_id, "parallel");
        assert_eq!(
            response.results,
            vec![SearchResult {
                url: "https://parallel.example.com".into(),
                title: Some("effect".into()),
                content: Some("parallel: effect".into()),
                published: None,
            }]
        );
        let error = fixture.service.query(QueryInput::new("default"), QueryOptions::default()).await.unwrap_err();
        assert_eq!(error, QueryError::ProviderRequired);
        assert_eq!(parallel_calls.lock().await.as_slice(), [ProviderInput { query: "effect".into() }]);
        assert!(exa_calls.lock().await.is_empty());
    }

    #[tokio::test]
    async fn explicit_provider_errors_when_missing() {
        let fixture = Fixture::new();
        fixture.register("exa").await;
        let error = fixture
            .service
            .query(
                QueryInput { query: "q".into(), provider_id: Some("missing".into()) },
                QueryOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error, QueryError::ProviderNotFound { provider_id: "missing".into() });
    }

    #[tokio::test]
    async fn uses_the_default_set_by_configuration_and_keeps_it_above_the_persisted_selection() {
        let fixture = Fixture::new();
        fixture.register("exa").await;
        fixture.register("parallel").await;
        fixture.service.set_default_selection(Some(Selection::Id("parallel".into()))).await;
        let response = fixture.service.query(QueryInput::new("configured"), QueryOptions::default()).await.unwrap();
        assert_eq!(response.provider_id, "parallel");

        fixture.service.select(Selection::Id("exa".into())).await;
        let response = fixture.service.query(QueryInput::new("still configured"), QueryOptions::default()).await.unwrap();
        assert_eq!(response.provider_id, "parallel");
    }

    #[tokio::test]
    async fn persists_the_selected_provider_in_the_kv_cell() {
        let fixture = Fixture::new();
        fixture.register("parallel").await;
        fixture.service.select(Selection::Id("parallel".into())).await;
        assert_eq!(fixture.service.stored_selection().await, Some(Value::String("parallel".into())));
        let response = fixture.service.query(QueryInput::new("remembered"), QueryOptions::default()).await.unwrap();
        assert_eq!(response.provider_id, "parallel");
    }

    #[tokio::test]
    async fn invalid_stored_selection_is_removed_and_ignored() {
        let fixture = Fixture::new();
        fixture.register("exa").await;
        fixture.service.set_stored_selection(Value::Bool(true)).await;
        assert_eq!(fixture.service.default().await.unwrap(), None);
        assert_eq!(fixture.service.stored_selection().await, None);
        assert_eq!(fixture.service.available().await, true);
    }

    #[tokio::test]
    async fn falls_back_when_the_configured_default_is_unavailable() {
        let fixture = Fixture::new();
        fixture.register("exa").await;
        fixture.service.set_default_selection(Some(Selection::Id("missing".into()))).await;
        let error = fixture.service.query(QueryInput::new("fallback"), QueryOptions::default()).await.unwrap_err();
        assert_eq!(error, QueryError::ProviderRequired);
    }

    #[tokio::test]
    async fn fails_when_web_search_is_explicitly_disabled() {
        let fixture = Fixture::new();
        fixture.register("exa").await;
        fixture.service.set_default_selection(Some(Selection::Disabled)).await;
        let error = fixture.service.query(QueryInput::new("disabled"), QueryOptions::default()).await.unwrap_err();
        assert_eq!(error, QueryError::Disabled);
        assert_eq!(fixture.service.default().await.unwrap_err(), QueryError::Disabled);
        assert!(!fixture.service.available().await);
    }

    #[tokio::test]
    async fn lists_providers_sorted_by_name() {
        let fixture = Fixture::new();
        fixture.register("parallel").await;
        fixture.register("exa").await;
        fixture.register("tavily").await;
        assert_eq!(
            fixture.service.providers().await,
            vec![
                ProviderInfo { id: "exa".into(), name: "EXA".into() },
                ProviderInfo { id: "parallel".into(), name: "PARALLEL".into() },
                ProviderInfo { id: "tavily".into(), name: "TAVILY".into() },
            ]
        );
    }

    #[tokio::test]
    async fn keeps_the_random_provider_across_queries_and_default_lookups() {
        let fixture = Fixture::new();
        fixture.register("exa").await;
        fixture.register("parallel").await;
        fixture.service.set_default_selection(Some(Selection::Random)).await;
        let first = fixture.service.query(QueryInput::new("first"), QueryOptions::default()).await.unwrap();
        assert!(["exa", "parallel"].contains(&first.provider_id.as_str()));
        assert_eq!(fixture.service.default().await.unwrap().unwrap().id, first.provider_id);
        for _ in 0..10 {
            let next = fixture.service.query(QueryInput::new("next"), QueryOptions::default()).await.unwrap();
            assert_eq!(next.provider_id, first.provider_id);
        }
    }

    #[tokio::test]
    async fn preserves_persisted_random_selection_and_keeps_its_provider() {
        let fixture = Fixture::new();
        fixture.register("exa").await;
        fixture.register("parallel").await;
        fixture.service.set_stored_selection(Value::String("random".into())).await;
        let first = fixture.service.query(QueryInput::new("legacy"), QueryOptions::default()).await.unwrap();
        let sticky = fixture.service.query(QueryInput::new("sticky"), QueryOptions::default()).await.unwrap();
        assert_eq!(sticky.provider_id, first.provider_id);
        fixture.service.select(Selection::Random).await;
        assert_eq!(fixture.service.stored_selection().await, Some(Value::String("random".into())));
        let canonical = fixture.service.query(QueryInput::new("canonical"), QueryOptions::default()).await.unwrap();
        assert_eq!(canonical.provider_id, first.provider_id);
    }

    #[tokio::test]
    async fn fails_over_on_rate_limits_with_random_and_keeps_the_replacement() {
        let fixture = Fixture::new();
        let (exa_calls, exa_failure) = fixture.register("exa").await;
        let (parallel_calls, parallel_failure) = fixture.register("parallel").await;
        fixture.service.set_default_selection(Some(Selection::Random)).await;
        let first = fixture.service.query(QueryInput::new("first"), QueryOptions::default()).await.unwrap();
        let (limited_calls, limited_failure, replacement_calls) = if first.provider_id == "exa" {
            (exa_calls, exa_failure.clone(), parallel_calls)
        } else {
            (parallel_calls, parallel_failure.clone(), exa_calls)
        };
        *limited_failure.lock().await = Some(WebSearchError::Http { status: 429, retry_after: None });
        let progress = std::sync::Mutex::new(Vec::new());
        let on_provider = |provider: &ProviderInfo| progress.lock().unwrap().push(provider.id.clone());
        let response = fixture
            .service
            .query(
                QueryInput::new("retry"),
                QueryOptions { session_id: None, on_provider: Some(&on_provider) },
            )
            .await
            .unwrap();
        assert_ne!(response.provider_id, first.provider_id);
        assert_eq!(*progress.lock().unwrap(), vec![first.provider_id.clone(), response.provider_id.clone()]);
        assert_eq!(limited_calls.lock().await.last().unwrap(), &ProviderInput { query: "retry".into() });
        assert_eq!(replacement_calls.lock().await.as_slice(), [ProviderInput { query: "retry".into() }]);

        *limited_failure.lock().await = None;
        fixture.advance(59_000);
        let cooling = fixture.service.query(QueryInput::new("cooling"), QueryOptions::default()).await.unwrap();
        assert_eq!(cooling.provider_id, response.provider_id);
        assert_eq!(limited_calls.lock().await.len(), 2);
        fixture.advance(1_000);
        let sticky = fixture.service.query(QueryInput::new("still sticky"), QueryOptions::default()).await.unwrap();
        assert_eq!(sticky.provider_id, response.provider_id);
        // The replacement cools down too, so the query moves back to the recovered provider.
        let replacement_failure = if response.provider_id == "exa" { exa_failure } else { parallel_failure };
        *replacement_failure.lock().await = Some(WebSearchError::Http { status: 429, retry_after: None });
        let recovered = fixture.service.query(QueryInput::new("recovered"), QueryOptions::default()).await.unwrap();
        assert_eq!(recovered.provider_id, first.provider_id);
    }

    #[tokio::test]
    async fn fails_promptly_when_all_providers_are_cooling_down() {
        let fixture = Fixture::new();
        let (exa_calls, exa_failure) = fixture.register("exa").await;
        let (parallel_calls, parallel_failure) = fixture.register("parallel").await;
        let (tavily_calls, tavily_failure) = fixture.register("tavily").await;
        fixture.service.select(Selection::Random).await;
        for failure in [&exa_failure, &parallel_failure, &tavily_failure] {
            *failure.lock().await = Some(WebSearchError::Http { status: 429, retry_after: None });
        }
        let error = fixture.service.query(QueryInput::new("limited"), QueryOptions::default()).await.unwrap_err();
        assert!(matches!(error, QueryError::Request { .. }));
        assert_eq!(exa_calls.lock().await.len(), 1);
        assert_eq!(parallel_calls.lock().await.len(), 1);
        assert_eq!(tavily_calls.lock().await.len(), 1);
        assert!(fixture.service.default().await.unwrap().is_some());
        let error = fixture.service.query(QueryInput::new("still limited"), QueryOptions::default()).await.unwrap_err();
        assert!(matches!(error, QueryError::Request { .. }));
        assert_eq!(exa_calls.lock().await.len(), 1);
        assert_eq!(parallel_calls.lock().await.len(), 1);
        assert_eq!(tavily_calls.lock().await.len(), 1);
    }

    #[tokio::test]
    async fn tries_each_provider_only_once_per_query_even_with_a_zero_cooldown() {
        let fixture = Fixture::new();
        let (exa_calls, exa_failure) = fixture.register("exa").await;
        let (parallel_calls, parallel_failure) = fixture.register("parallel").await;
        fixture.service.select(Selection::Random).await;
        *exa_failure.lock().await = Some(WebSearchError::Http { status: 429, retry_after: Some("0".into()) });
        *parallel_failure.lock().await = Some(WebSearchError::Http { status: 429, retry_after: Some("0".into()) });
        let error = fixture.service.query(QueryInput::new("limited"), QueryOptions::default()).await.unwrap_err();
        assert!(matches!(error, QueryError::Request { .. }));
        assert_eq!(exa_calls.lock().await.len(), 1);
        assert_eq!(parallel_calls.lock().await.len(), 1);
    }

    #[tokio::test]
    async fn respects_retry_after_values_and_recovers_after_cooldown() {
        let cases: Vec<(Option<&str>, i64)> = vec![
            (Some("120"), 120_000),
            (Some("Thu, 01 Jan 1970 00:02:00 GMT"), 120_000),
            (None, 60_000),
            (Some("invalid"), 60_000),
            (Some(""), 60_000),
            (Some("-1"), 60_000),
        ];
        for (header, millis) in cases {
            // Start at the Unix epoch so the HTTP date in the table is 120 s ahead.
            let (clock, now) = test_clock(0);
            let service = WebSearchService::with_clock(clock);
            let calls = Arc::new(Mutex::new(Vec::new()));
            let failure = Arc::new(Mutex::new(None));
            service
                .add_provider(provider("exa", "EXA", calls.clone(), failure.clone()))
                .await;
            service.select(Selection::Random).await;
            *failure.lock().await = Some(WebSearchError::Http {
                status: 429,
                retry_after: header.map(str::to_string),
            });
            let error = service.query(QueryInput::new("limited"), QueryOptions::default()).await.unwrap_err();
            assert!(matches!(error, QueryError::Request { .. }), "header {header:?}");
            *failure.lock().await = None;
            now.fetch_add(millis - 1, Ordering::SeqCst);
            let error = service.query(QueryInput::new("early"), QueryOptions::default()).await.unwrap_err();
            assert!(matches!(error, QueryError::Request { .. }), "header {header:?}");
            assert_eq!(calls.lock().await.len(), 1, "header {header:?}");
            now.fetch_add(1, Ordering::SeqCst);
            let response = service.query(QueryInput::new("recovered"), QueryOptions::default()).await.unwrap();
            assert_eq!(response.provider_id, "exa", "header {header:?}");
            assert_eq!(calls.lock().await.len(), 2, "header {header:?}");
        }
    }

    #[tokio::test]
    async fn does_not_rotate_or_cool_down_providers_for_other_failures() {
        let fixture = Fixture::new();
        let (exa_calls, exa_failure) = fixture.register("exa").await;
        let (parallel_calls, parallel_failure) = fixture.register("parallel").await;
        fixture.service.select(Selection::Random).await;
        let first = fixture.service.query(QueryInput::new("first"), QueryOptions::default()).await.unwrap();
        let (provider_calls, provider_failure, other_calls) = if first.provider_id == "exa" {
            (exa_calls, exa_failure, parallel_calls)
        } else {
            (parallel_calls, parallel_failure, exa_calls)
        };
        for cause in [
            WebSearchError::Http { status: 401, retry_after: None },
            WebSearchError::Http { status: 500, retry_after: None },
            WebSearchError::Message("timeout".into()),
        ] {
            *provider_failure.lock().await = Some(cause.clone());
            let error = fixture.service.query(QueryInput::new("failure"), QueryOptions::default()).await.unwrap_err();
            assert_eq!(
                error,
                QueryError::Request { provider_id: first.provider_id.clone(), cause }
            );
            assert_eq!(fixture.service.default().await.unwrap().unwrap().id, first.provider_id);
        }
        *provider_failure.lock().await = None;
        let recovered = fixture.service.query(QueryInput::new("recovered"), QueryOptions::default()).await.unwrap();
        assert_eq!(recovered.provider_id, first.provider_id);
        assert_eq!(provider_calls.lock().await.len(), 5);
        assert!(other_calls.lock().await.is_empty());
    }

    #[tokio::test]
    async fn does_not_fail_over_fixed_or_explicitly_requested_providers() {
        let fixture = Fixture::new();
        let (exa_calls, exa_failure) = fixture.register("exa").await;
        let (parallel_calls, _) = fixture.register("parallel").await;
        *exa_failure.lock().await = Some(WebSearchError::Http { status: 429, retry_after: None });
        fixture.service.select(Selection::Id("exa".into())).await;
        let error = fixture.service.query(QueryInput::new("fixed"), QueryOptions::default()).await.unwrap_err();
        assert!(matches!(error, QueryError::Request { provider_id, .. } if provider_id == "exa"));
        fixture.service.select(Selection::Random).await;
        let error = fixture
            .service
            .query(
                QueryInput { query: "explicit".into(), provider_id: Some("exa".into()) },
                QueryOptions::default(),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, QueryError::Request { provider_id, .. } if provider_id == "exa"));
        assert_eq!(exa_calls.lock().await.len(), 2);
        assert!(parallel_calls.lock().await.is_empty());
    }

    #[tokio::test]
    async fn reselects_when_the_active_provider_is_removed_or_updated() {
        let fixture = Fixture::new();
        fixture.register("exa").await;
        fixture.service.select(Selection::Random).await;
        assert_eq!(fixture.service.query(QueryInput::new("first"), QueryOptions::default()).await.unwrap().provider_id, "exa");
        fixture.register("parallel").await;
        assert_eq!(
            fixture.service.query(QueryInput::new("still sticky"), QueryOptions::default()).await.unwrap().provider_id,
            "exa"
        );
        fixture.service.remove_provider("exa").await;
        assert_eq!(
            fixture.service.query(QueryInput::new("removed"), QueryOptions::default()).await.unwrap().provider_id,
            "parallel"
        );

        // Re-adding exa gives a new registration; the affinity still points at parallel.
        let (calls, _) = fixture.register("exa").await;
        let updated = ProviderImplementation::from_fn("parallel", "Updated Parallel", |_| async { Ok(vec![]) });
        fixture.service.add_provider(updated).await;
        assert_eq!(
            fixture.service.default().await.unwrap().unwrap(),
            ProviderInfo { id: "parallel".into(), name: "Updated Parallel".into() }
        );
        assert_eq!(fixture.service.query(QueryInput::new("updated"), QueryOptions::default()).await.unwrap().results, Vec::new());
        assert!(calls.lock().await.is_empty());
    }

    #[tokio::test]
    async fn keeps_independent_session_affinities_and_does_not_overwrite_peers() {
        let fixture = Fixture::new();
        let (exa_calls, exa_failure) = fixture.register("exa").await;
        fixture.service.select(Selection::Random).await;
        let session = |id: &str| QueryOptions { session_id: Some(id.to_string()), on_provider: None };
        fixture.service.query(QueryInput::new("location"), QueryOptions::default()).await.unwrap();
        fixture.service.query(QueryInput::new("first"), session("ses_first")).await.unwrap();
        fixture.service.query(QueryInput::new("second"), session("ses_second")).await.unwrap();
        fixture.register("parallel").await;
        *exa_failure.lock().await = Some(WebSearchError::Http { status: 429, retry_after: None });
        let switched = fixture.service.query(QueryInput::new("switch"), session("ses_first")).await.unwrap();
        assert_eq!(switched.provider_id, "parallel");
        // Even while Exa is cooling down, inspection must not reroute any caller.
        assert_eq!(fixture.service.default().await.unwrap().unwrap().id, "exa");
        *exa_failure.lock().await = None;
        fixture.advance(60_000);
        let peer = fixture.service.query(QueryInput::new("peer"), session("ses_second")).await.unwrap();
        assert_eq!(peer.provider_id, "exa");
        let location = fixture.service.query(QueryInput::new("location"), QueryOptions::default()).await.unwrap();
        assert_eq!(location.provider_id, "exa");
        let sticky = fixture.service.query(QueryInput::new("sticky replacement"), session("ses_first")).await.unwrap();
        assert_eq!(sticky.provider_id, "parallel");
        assert_eq!(exa_calls.lock().await.len(), 6);
    }

    #[tokio::test]
    async fn forgets_session_affinity_on_session_delete_or_move() {
        let fixture = Fixture::new();
        fixture.register("exa").await;
        fixture.service.select(Selection::Random).await;
        fixture
            .service
            .query(QueryInput::new("seed"), QueryOptions { session_id: Some("ses_first".into()), on_provider: None })
            .await
            .unwrap();
        fixture.service.remove_provider("exa").await;
        fixture.register("parallel").await;
        fixture.service.forget_session("ses_first").await;
        let response = fixture
            .service
            .query(QueryInput::new("new affinity"), QueryOptions { session_id: Some("ses_first".into()), on_provider: None })
            .await
            .unwrap();
        assert_eq!(response.provider_id, "parallel");
    }

    #[test]
    fn cooldown_millis_matches_the_reference_table() {
        let now = 1_000_000;
        assert_eq!(cooldown_millis(Some("120"), now), 120_000);
        assert_eq!(cooldown_millis(Some("Thu, 01 Jan 1970 00:02:00 GMT"), 0), 120_000);
        assert_eq!(cooldown_millis(None, now), 60_000);
        assert_eq!(cooldown_millis(Some("invalid"), now), 60_000);
        assert_eq!(cooldown_millis(Some(""), now), 60_000);
        assert_eq!(cooldown_millis(Some("-1"), now), 60_000);
        assert_eq!(cooldown_millis(Some(" 0.5 "), now), 500);
    }

    #[test]
    fn date_parse_reads_iso_forms_like_javascript() {
        assert_eq!(date_parse("2026-07-25T00:00:00.000Z"), Some(1_784_937_600_000));
        assert_eq!(date_parse("2026-07-25"), Some(1_784_937_600_000));
        assert_eq!(date_parse("2026-07-25T02:00:00+02:00"), Some(1_784_937_600_000));
        assert_eq!(date_parse("Thu, 01 Jan 1970 00:02:00 GMT"), Some(120_000));
        assert_eq!(date_parse("not a date"), None);
        assert_eq!(date_parse(""), None);
    }
}
