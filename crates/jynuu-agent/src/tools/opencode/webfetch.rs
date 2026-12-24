//! Port of OpenCode `tool/plugin/webfetch.ts` (with `tool/html-markdown.ts`
//! and `tool/http-body.ts` in `support/`).
//!
//! Fetches an HTTP or HTTPS URL with manual redirect handling, checks every
//! redirect target, enforces the response size cap and timeout, rejects
//! non-textual bodies, and converts HTML to Markdown or text on request.
//!
//! OpenCode asserts the `webfetch` permission before fetching and checks each
//! redirect target with `assertNotDenied`. This app's default agent allows
//! `webfetch` for every resource, so `requires_approval` is `false` and the
//! redirect check hook is a no-op unless a caller supplies one.

use super::support::html_markdown::{
    convert_html_to_markdown, extract_text_from_html, MAX_MARKDOWN_BYTES,
};
use super::support::mime;
use crate::tools::{Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use reqwest::header::{ACCEPT, ACCEPT_LANGUAGE, CONTENT_LENGTH, CONTENT_TYPE, LOCATION, USER_AGENT};
use reqwest::Url;
use serde_json::{json, Value};
use std::time::Duration;

pub const NAME: &str = "webfetch";
pub const MAX_RESPONSE_BYTES: usize = MAX_MARKDOWN_BYTES;
pub const DEFAULT_TIMEOUT_SECONDS: u64 = 30;
pub const MAX_TIMEOUT_SECONDS: u64 = 120;
pub const MAX_REDIRECTS: usize = 10;

pub const DESCRIPTION: &str = "Fetch content from an HTTP or HTTPS URL and return it as text, markdown, or HTML. Markdown is the default.

Use a more targeted tool when one is available. This tool is read-only. Large text results may be replaced with a preview while the complete output is retained in managed storage.";

pub const OPENCODE_USER_AGENT: &str =
    "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko); compatible; OpenCode-User/1.0; +https://opencode.ai";
const CLOUDFLARE_RETRY_USER_AGENT: &str = "opencode";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Text,
    Markdown,
    Html,
}

impl Format {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "text" => Some(Self::Text),
            "markdown" => Some(Self::Markdown),
            "html" => Some(Self::Html),
            _ => None,
        }
    }

    fn accept_header(self) -> &'static str {
        match self {
            Self::Markdown => {
                "text/markdown;q=1.0, text/x-markdown;q=0.9, text/plain;q=0.8, text/html;q=0.7, */*;q=0.1"
            }
            Self::Text => "text/plain;q=1.0, text/markdown;q=0.9, text/html;q=0.8, */*;q=0.1",
            Self::Html => {
                "text/html;q=1.0, application/xhtml+xml;q=0.9, text/plain;q=0.8, text/markdown;q=0.7, */*;q=0.1"
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WebFetchInput {
    pub url: String,
    pub format: Format,
    pub timeout_seconds: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchResult {
    pub content_type: String,
    pub output: String,
}

/// Validate the decoded `webfetch` input the way the Effect schema does:
/// `url` is required, `format` defaults to `markdown`, and `timeout` must be
/// finite, greater than zero and at most `MAX_TIMEOUT_SECONDS`.
pub fn parse_input(args: &Value) -> Result<WebFetchInput, String> {
    let url = match args.get("url") {
        Some(Value::String(url)) => url.clone(),
        _ => return Err("webfetch requires a `url` argument".to_string()),
    };
    let format = match args.get("format") {
        None | Some(Value::Null) => Format::Markdown,
        Some(Value::String(value)) => Format::parse(value)
            .ok_or_else(|| "format must be one of: text, markdown, html".to_string())?,
        Some(_) => return Err("format must be one of: text, markdown, html".to_string()),
    };
    let timeout_seconds = match args.get("timeout") {
        None | Some(Value::Null) => None,
        Some(Value::Number(number)) => {
            let value = number.as_f64().unwrap_or(f64::NAN);
            if !value.is_finite() || value <= 0.0 || value > MAX_TIMEOUT_SECONDS as f64 {
                return Err(format!(
                    "Timeout must be greater than 0 and at most {} seconds",
                    MAX_TIMEOUT_SECONDS
                ));
            }
            Some(value)
        }
        Some(_) => {
            return Err(format!(
                "Timeout must be greater than 0 and at most {} seconds",
                MAX_TIMEOUT_SECONDS
            ))
        }
    };
    Ok(WebFetchInput { url, format, timeout_seconds })
}

/// `assertHttpUrl`: only http(s) URLs without embedded credentials.
pub fn assert_http_url(url: &Url) -> Result<(), String> {
    if url.scheme() != "http" && url.scheme() != "https" {
        return Err("URL must use http:// or https://".to_string());
    }
    // Rules match the URL, so `https://user@evil.com` would slip past a rule
    // for `https://evil.com/*`.
    if !url.username().is_empty() || !url.password().unwrap_or("").is_empty() {
        return Err("URL must not include credentials".to_string());
    }
    Ok(())
}

fn is_image_attachment(mime: &str) -> bool {
    mime.starts_with("image/") && mime != "image/svg+xml" && mime != "image/vnd.fastbidsheet"
}

fn convert(content: &str, content_type: &str, format: Format) -> String {
    if !content_type.contains("text/html") {
        return content.to_string();
    }
    match format {
        Format::Markdown => convert_html_to_markdown(content),
        Format::Text => extract_text_from_html(content),
        Format::Html => content.to_string(),
    }
}

/// `new TextDecoder().decode(body)`: UTF-8 with replacement characters and a
/// leading byte-order mark stripped.
fn decode_text(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    match text.strip_prefix('\u{feff}') {
        Some(rest) => rest.to_string(),
        None => text.into_owned(),
    }
}

/// `Number.parseInt(value, 10)` guarded by `Number.isSafeInteger` and `>= 0`.
fn parse_content_length(value: &str) -> Option<u64> {
    const MAX_SAFE_INTEGER: i64 = 9_007_199_254_740_991;
    let trimmed = value.trim_start();
    let (sign, rest) = match trimmed.strip_prefix('-') {
        Some(rest) => (-1i64, rest),
        None => (1i64, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    let digits: String = rest.chars().take_while(|ch| ch.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let parsed: i64 = digits.parse().unwrap_or(i64::MAX);
    if parsed > MAX_SAFE_INTEGER {
        return None;
    }
    let parsed = sign * parsed;
    if parsed < 0 {
        None
    } else {
        Some(parsed as u64)
    }
}

#[derive(Debug)]
enum FetchError {
    Cloudflare { url: String },
    Message(String),
}

impl FetchError {
    fn message(self) -> String {
        match self {
            Self::Cloudflare { url } => {
                format!("StatusCode: non 2xx status code (403 GET {})", url)
            }
            Self::Message(message) => message,
        }
    }
}

async fn collect_body(mut response: reqwest::Response) -> Result<Vec<u8>, FetchError> {
    let too_large = || {
        FetchError::Message(format!(
            "Response too large (exceeds {} byte limit)",
            MAX_RESPONSE_BYTES
        ))
    };
    let declared = response
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(parse_content_length);
    if let Some(size) = declared {
        if size > MAX_RESPONSE_BYTES as u64 {
            return Err(too_large());
        }
    }
    let capacity = declared
        .map(|size| size.min(MAX_RESPONSE_BYTES as u64) as usize)
        .unwrap_or(64 * 1024);
    let mut body: Vec<u8> = Vec::with_capacity(capacity);
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                if chunk.is_empty() {
                    continue;
                }
                if body.len() + chunk.len() > MAX_RESPONSE_BYTES {
                    return Err(too_large());
                }
                body.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(error) => return Err(FetchError::Message(error.to_string())),
        }
    }
    Ok(body)
}

async fn execute<F>(
    client: &reqwest::Client,
    url: &str,
    format: Format,
    user_agent: &str,
    check_redirect: &F,
) -> Result<reqwest::Response, FetchError>
where
    F: Fn(&str) -> Result<(), String> + Sync,
{
    let mut current = url.to_string();
    let mut redirects = 0usize;
    loop {
        let response = client
            .get(&current)
            .header(USER_AGENT, user_agent)
            .header(ACCEPT, format.accept_header())
            .header(ACCEPT_LANGUAGE, "en-US,en;q=0.9")
            .send()
            .await
            .map_err(|error| FetchError::Message(error.to_string()))?;
        let status = response.status().as_u16();
        let location = response
            .headers()
            .get(LOCATION)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        if matches!(status, 301 | 302 | 303 | 307 | 308) && location.is_some() {
            if redirects >= MAX_REDIRECTS {
                return Err(FetchError::Message(format!(
                    "Too many redirects (more than {})",
                    MAX_REDIRECTS
                )));
            }
            let location = location.unwrap_or_default();
            let mut target = Url::parse(&current)
                .map_err(|_| FetchError::Message("Invalid URL".to_string()))?
                .join(&location)
                .map_err(|_| FetchError::Message("Invalid URL".to_string()))?;
            assert_http_url(&target).map_err(FetchError::Message)?;
            target.set_fragment(None);
            let next = target.to_string();
            check_redirect(&next).map_err(FetchError::Message)?;
            current = next;
            redirects += 1;
            continue;
        }
        if !(200..300).contains(&status) {
            let challenge = status == 403
                && response
                    .headers()
                    .get("cf-mitigated")
                    .and_then(|value| value.to_str().ok())
                    == Some("challenge");
            if challenge {
                return Err(FetchError::Cloudflare { url: current });
            }
            return Err(FetchError::Message(format!(
                "StatusCode: non 2xx status code ({} GET {})",
                status, current
            )));
        }
        return Ok(response);
    }
}

async fn fetch_body<F>(
    input: &WebFetchInput,
    check_redirect: &F,
) -> Result<(String, Vec<u8>), FetchError>
where
    F: Fn(&str) -> Result<(), String> + Sync,
{
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|error| FetchError::Message(error.to_string()))?;
    let response = match execute(
        &client,
        &input.url,
        input.format,
        OPENCODE_USER_AGENT,
        check_redirect,
    )
    .await
    {
        Err(FetchError::Cloudflare { .. }) => {
            execute(
                &client,
                &input.url,
                input.format,
                CLOUDFLARE_RETRY_USER_AGENT,
                check_redirect,
            )
            .await
        }
        other => other,
    }?;
    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_string();
    let mime = mime::essence(&content_type);
    if is_image_attachment(&mime) {
        return Err(FetchError::Message(format!(
            "Unsupported fetched image content type: {}",
            mime
        )));
    }
    if !mime::is_textual(&mime) {
        return Err(FetchError::Message(format!(
            "Unsupported fetched file content type: {}",
            mime
        )));
    }
    let body = collect_body(response).await?;
    Ok((content_type, body))
}

/// Fetch `input.url` with OpenCode's redirect, size, timeout and content-type
/// rules. `check_redirect` is OpenCode's `permission.assertNotDenied` hook for
/// every redirect target.
pub async fn fetch<F>(input: &WebFetchInput, check_redirect: &F) -> Result<FetchResult, String>
where
    F: Fn(&str) -> Result<(), String> + Sync,
{
    let timeout = Duration::from_secs_f64(
        input
            .timeout_seconds
            .unwrap_or(DEFAULT_TIMEOUT_SECONDS as f64),
    );
    let fetched = tokio::time::timeout(timeout, fetch_body(input, check_redirect)).await;
    let (content_type, body) = match fetched {
        Err(_) => return Err("Request timed out".to_string()),
        Ok(Err(error)) => return Err(error.message()),
        Ok(Ok(value)) => value,
    };
    let content = decode_text(&body);
    let output = convert(&content, &content_type, input.format);
    Ok(FetchResult { content_type, output })
}

pub struct WebFetchTool;

#[async_trait]
impl Tool for WebFetchTool {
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
                "url": {"type": "string", "description": "The HTTP or HTTPS URL to fetch content from"},
                "format": {
                    "type": "string",
                    "enum": ["text", "markdown", "html"],
                    "default": "markdown",
                    "description": "The format to return the content in. Defaults to markdown."
                },
                "timeout": {"type": "number", "description": format!("Optional timeout in seconds (maximum: {})", MAX_TIMEOUT_SECONDS)}
            },
            "required": ["url"]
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
        // Rules match the URL as written. The fragment is never sent, and
        // would keep a rule for the exact URL from matching.
        let url = input.url.split('#').next().unwrap_or("").to_string();
        let parsed = Url::parse(&url).map_err(|_| ToolError::Message("Invalid URL".to_string()))?;
        assert_http_url(&parsed).map_err(ToolError::Message)?;
        let fetch_input = WebFetchInput {
            url: url.clone(),
            format: input.format,
            timeout_seconds: input.timeout_seconds,
        };
        let check = |_: &str| Ok(());
        let result = fetch(&fetch_input, &check).await.map_err(ToolError::Message)?;
        Ok(ToolOutput::text(format!("Fetched {}", input.url), result.output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn defaults_format_and_rejects_invalid_timeout_controls() {
        let input = parse_input(&json!({"url": "https://example.com"})).unwrap();
        assert_eq!(input.format, Format::Markdown);
        assert_eq!(input.timeout_seconds, None);
        assert!(parse_input(&json!({"url": "https://example.com", "timeout": 0})).is_err());
        assert!(parse_input(&json!({
            "url": "https://example.com",
            "timeout": MAX_TIMEOUT_SECONDS + 1
        }))
        .is_err());
        assert!(parse_input(&json!({"url": "https://example.com", "timeout": 1.5})).is_ok());
        assert!(parse_input(&json!({"url": "https://example.com", "format": "pdf"})).is_err());
        assert!(parse_input(&json!({})).is_err());
    }

    #[test]
    fn validates_scheme_and_credentials() {
        assert_eq!(
            assert_http_url(&Url::parse("file:///etc/passwd").unwrap()),
            Err("URL must use http:// or https://".to_string())
        );
        assert_eq!(
            assert_http_url(&Url::parse("https://user@example.com/").unwrap()),
            Err("URL must not include credentials".to_string())
        );
        assert!(assert_http_url(&Url::parse("https://Example.com#top").unwrap()).is_ok());
        assert!(assert_http_url(&Url::parse("http://localhost/private").unwrap()).is_ok());
    }

    #[test]
    fn accept_headers_match_the_requested_format() {
        assert_eq!(
            Format::Markdown.accept_header(),
            "text/markdown;q=1.0, text/x-markdown;q=0.9, text/plain;q=0.8, text/html;q=0.7, */*;q=0.1"
        );
        assert_eq!(
            Format::Text.accept_header(),
            "text/plain;q=1.0, text/markdown;q=0.9, text/html;q=0.8, */*;q=0.1"
        );
        assert_eq!(
            Format::Html.accept_header(),
            "text/html;q=1.0, application/xhtml+xml;q=0.9, text/plain;q=0.8, text/markdown;q=0.7, */*;q=0.1"
        );
    }

    #[test]
    fn converts_html_only_for_html_content_types() {
        let html = "<h1>Hello</h1><p>world</p><script>bad()</script>";
        assert_eq!(convert(html, "text/html; charset=utf-8", Format::Markdown), "# Hello\n\nworld");
        assert_eq!(convert(html, "text/html; charset=utf-8", Format::Text), "Helloworld");
        assert_eq!(convert(html, "text/html", Format::Html), html);
        assert_eq!(convert(html, "text/plain", Format::Markdown), html);
    }

    #[test]
    fn parses_content_length_like_parse_int() {
        assert_eq!(parse_content_length("123"), Some(123));
        assert_eq!(parse_content_length(" 42abc"), Some(42));
        assert_eq!(parse_content_length("-1"), None);
        assert_eq!(parse_content_length("abc"), None);
        assert_eq!(parse_content_length("999999999999999999999999"), None);
    }

    #[test]
    fn decodes_utf8_and_strips_bom() {
        assert_eq!(decode_text(b"\xef\xbb\xbfhello"), "hello");
        assert_eq!(decode_text(b"caf\xc3\xa9"), "café");
        assert_eq!(decode_text(b"bad\xffbyte"), "bad\u{fffd}byte");
    }

    // ---- Local HTTP server -------------------------------------------------

    struct TestRequest {
        path: String,
        url: String,
        headers: HashMap<String, String>,
    }

    struct TestResponse {
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        declared_length: Option<u64>,
        delay: Option<Duration>,
    }

    impl TestResponse {
        fn new(status: u16, body: impl Into<Vec<u8>>) -> Self {
            Self {
                status,
                headers: Vec::new(),
                body: body.into(),
                declared_length: None,
                delay: None,
            }
        }

        fn header(mut self, name: &str, value: &str) -> Self {
            self.headers.push((name.to_string(), value.to_string()));
            self
        }

        fn declared_length(mut self, length: u64) -> Self {
            self.declared_length = Some(length);
            self
        }

        fn delay(mut self, delay: Duration) -> Self {
            self.delay = Some(delay);
            self
        }
    }

    type Handler = Arc<dyn Fn(&TestRequest) -> TestResponse + Send + Sync>;

    struct TestServer {
        base: String,
        requests: Arc<Mutex<Vec<TestRequest>>>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    async fn serve<F>(handler: F) -> TestServer
    where
        F: Fn(&TestRequest) -> TestResponse + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = requests.clone();
        let handler: Handler = Arc::new(handler);
        let task = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let recorded = recorded.clone();
                let handler = handler.clone();
                tokio::spawn(async move {
                    let mut buffer = Vec::new();
                    let mut chunk = [0u8; 1024];
                    loop {
                        match stream.read(&mut chunk).await {
                            Ok(0) => return,
                            Ok(read) => {
                                buffer.extend_from_slice(&chunk[..read]);
                                if buffer.windows(4).any(|window| window == b"\r\n\r\n") {
                                    break;
                                }
                            }
                            Err(_) => return,
                        }
                    }
                    let text = String::from_utf8_lossy(&buffer);
                    let mut lines = text.split("\r\n");
                    let request_line = lines.next().unwrap_or("");
                    let mut parts = request_line.split(' ');
                    let method = parts.next().unwrap_or("GET");
                    let path = parts.next().unwrap_or("/").to_string();
                    let mut headers = HashMap::new();
                    for line in lines {
                        if let Some((name, value)) = line.split_once(':') {
                            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
                        }
                    }
                    let host = headers.get("host").cloned().unwrap_or_default();
                    let request = TestRequest {
                        url: format!("http://{}{}", host, path),
                        path: path.clone(),
                        headers,
                    };
                    let response = handler(&request);
                    recorded.lock().unwrap().push(request);
                    if let Some(delay) = response.delay {
                        tokio::time::sleep(delay).await;
                    }
                    let reason = match response.status {
                        200 => "OK",
                        301 => "Moved Permanently",
                        302 => "Found",
                        307 => "Temporary Redirect",
                        403 => "Forbidden",
                        404 => "Not Found",
                        _ => "Status",
                    };
                    let mut head = format!("HTTP/1.1 {} {}\r\n", response.status, reason);
                    for (name, value) in &response.headers {
                        head.push_str(&format!("{}: {}\r\n", name, value));
                    }
                    let length = response
                        .declared_length
                        .unwrap_or(response.body.len() as u64);
                    head.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", length));
                    let _ = stream.write_all(head.as_bytes()).await;
                    let _ = stream.write_all(&response.body).await;
                    let _ = stream.shutdown().await;
                    let _ = method;
                });
            }
        });
        TestServer { base: format!("http://127.0.0.1:{}", addr.port()), requests, task }
    }

    fn ok_plain(body: &'static str) -> impl Fn(&TestRequest) -> TestResponse {
        move |_| TestResponse::new(200, body).header("content-type", "text/plain")
    }

    #[tokio::test]
    async fn fetches_plain_text_with_opencode_headers() {
        let server = serve(ok_plain("hello")).await;
        let url = format!("{}/public", server.base);
        let input = WebFetchInput { url: url.clone(), format: Format::Text, timeout_seconds: Some(4.0) };
        let result = fetch(&input, &|_: &str| Ok(())).await.unwrap();
        assert_eq!(result.content_type, "text/plain");
        assert_eq!(result.output, "hello");
        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].url, url);
        let headers = &requests[0].headers;
        assert_eq!(headers.get("accept").map(String::as_str), Some(Format::Text.accept_header()));
        assert_eq!(headers.get("accept-language").map(String::as_str), Some("en-US,en;q=0.9"));
        assert_eq!(headers.get("user-agent").map(String::as_str), Some(OPENCODE_USER_AGENT));
        assert!(!headers.contains_key("sec-fetch-mode"));
    }

    #[tokio::test]
    async fn follows_redirects_and_checks_each_target() {
        let server = serve(|request| {
            if request.path == "/redirect" {
                TestResponse::new(302, "").header("location", "/target")
            } else {
                TestResponse::new(200, "redirected").header("content-type", "text/plain")
            }
        })
        .await;
        let url = format!("{}/redirect", server.base);
        let checked = Arc::new(Mutex::new(Vec::new()));
        let check_checked = checked.clone();
        let check = move |next: &str| {
            check_checked.lock().unwrap().push(next.to_string());
            Ok(())
        };
        let input = WebFetchInput { url, format: Format::Text, timeout_seconds: None };
        let result = fetch(&input, &check).await.unwrap();
        assert_eq!(result.output, "redirected");
        assert_eq!(checked.lock().unwrap().as_slice(), [format!("{}/target", server.base)]);
        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        for request in requests.iter() {
            assert_eq!(
                request.headers.get("user-agent").map(String::as_str),
                Some(OPENCODE_USER_AGENT)
            );
            assert_eq!(
                request.headers.get("accept").map(String::as_str),
                Some(Format::Text.accept_header())
            );
        }
    }

    #[tokio::test]
    async fn stops_at_redirect_target_the_rules_deny() {
        let server = serve(|request| {
            if request.path == "/start" {
                TestResponse::new(302, "").header("location", "http://169.254.169.254/latest/meta-data")
            } else {
                TestResponse::new(200, "unexpected")
            }
        })
        .await;
        let url = format!("{}/start", server.base);
        let check = |next: &str| {
            if next == "http://169.254.169.254/latest/meta-data" {
                Err("Permission denied: webfetch".to_string())
            } else {
                Ok(())
            }
        };
        let input = WebFetchInput { url, format: Format::Text, timeout_seconds: None };
        let error = fetch(&input, &check).await.unwrap_err();
        assert_eq!(error, "Permission denied: webfetch");
        assert_eq!(server.requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn rejects_redirects_to_non_http_schemes_and_endless_chains() {
        let server = serve(|_| TestResponse::new(301, "").header("location", "file:///etc/passwd")).await;
        let url = format!("{}/a", server.base);
        let checked = Arc::new(Mutex::new(0usize));
        let counter = checked.clone();
        let check = move |_: &str| {
            *counter.lock().unwrap() += 1;
            Ok(())
        };
        let input = WebFetchInput { url: url.clone(), format: Format::Text, timeout_seconds: None };
        assert_eq!(fetch(&input, &check).await.unwrap_err(), "URL must use http:// or https://");
        assert_eq!(*checked.lock().unwrap(), 0);

        let loop_server = serve(|request| {
            TestResponse::new(307, "").header("location", &format!("{}x", request.url))
        })
        .await;
        let url = format!("{}/a", loop_server.base);
        let input = WebFetchInput { url, format: Format::Text, timeout_seconds: None };
        let error = fetch(&input, &|_: &str| Ok(())).await.unwrap_err();
        assert_eq!(error, format!("Too many redirects (more than {})", MAX_REDIRECTS));
        assert_eq!(loop_server.requests.lock().unwrap().len(), MAX_REDIRECTS + 1);
    }

    #[tokio::test]
    async fn converts_html_to_requested_markdown_and_text() {
        let server = serve(|_| {
            TestResponse::new(200, "<h1>Hello</h1><p>world</p><script>bad()</script>")
                .header("content-type", "text/html; charset=utf-8")
        })
        .await;
        let url = format!("{}/", server.base);
        let markdown = fetch(
            &WebFetchInput { url: url.clone(), format: Format::Markdown, timeout_seconds: None },
            &|_: &str| Ok(()),
        )
        .await
        .unwrap();
        assert_eq!(markdown.output, "# Hello\n\nworld");
        let text = fetch(
            &WebFetchInput { url, format: Format::Text, timeout_seconds: None },
            &|_: &str| Ok(()),
        )
        .await
        .unwrap();
        assert_eq!(text.output, "Helloworld");
    }

    #[tokio::test]
    async fn rejects_declared_and_streamed_oversized_bodies() {
        let server = serve(|request| {
            if request.path == "/declared" {
                TestResponse::new(200, "small")
                    .header("content-type", "text/plain")
                    .declared_length(MAX_RESPONSE_BYTES as u64 + 1)
            } else {
                TestResponse::new(200, vec![b'x'; MAX_RESPONSE_BYTES + 1])
                    .header("content-type", "text/plain")
            }
        })
        .await;
        let expected = format!("Response too large (exceeds {} byte limit)", MAX_RESPONSE_BYTES);
        for path in ["/declared", "/streamed"] {
            let url = format!("{}{}", server.base, path);
            let input = WebFetchInput { url, format: Format::Text, timeout_seconds: None };
            assert_eq!(fetch(&input, &|_: &str| Ok(())).await.unwrap_err(), expected);
        }
    }

    #[tokio::test]
    async fn keeps_images_and_files_unsupported() {
        let server = serve(|request| {
            if request.path == "/image" {
                TestResponse::new(200, "png").header("content-type", "image/png")
            } else {
                TestResponse::new(200, "pdf").header("content-type", "application/pdf")
            }
        })
        .await;
        let image = WebFetchInput {
            url: format!("{}/image", server.base),
            format: Format::Html,
            timeout_seconds: None,
        };
        assert_eq!(
            fetch(&image, &|_: &str| Ok(())).await.unwrap_err(),
            "Unsupported fetched image content type: image/png"
        );
        let file = WebFetchInput {
            url: format!("{}/file", server.base),
            format: Format::Html,
            timeout_seconds: None,
        };
        assert_eq!(
            fetch(&file, &|_: &str| Ok(())).await.unwrap_err(),
            "Unsupported fetched file content type: application/pdf"
        );
    }

    #[tokio::test]
    async fn retries_cloudflare_challenges_with_an_honest_user_agent() {
        let attempts = Arc::new(Mutex::new(0usize));
        let counter = attempts.clone();
        let server = serve(move |_| {
            let mut count = counter.lock().unwrap();
            *count += 1;
            if *count == 1 {
                TestResponse::new(403, "challenge").header("cf-mitigated", "challenge")
            } else {
                TestResponse::new(200, "ok").header("content-type", "text/plain")
            }
        })
        .await;
        let input = WebFetchInput {
            url: format!("{}/", server.base),
            format: Format::Text,
            timeout_seconds: None,
        };
        let result = fetch(&input, &|_: &str| Ok(())).await.unwrap();
        assert_eq!(result.output, "ok");
        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].headers.get("user-agent").map(String::as_str), Some(OPENCODE_USER_AGENT));
        assert_eq!(requests[1].headers.get("user-agent").map(String::as_str), Some("opencode"));
    }

    #[tokio::test]
    async fn does_not_retry_ordinary_403_responses() {
        let server = serve(|_| TestResponse::new(403, "forbidden")).await;
        let url = format!("{}/forbidden", server.base);
        let input = WebFetchInput { url: url.clone(), format: Format::Text, timeout_seconds: None };
        assert_eq!(
            fetch(&input, &|_: &str| Ok(())).await.unwrap_err(),
            format!("StatusCode: non 2xx status code (403 GET {})", url)
        );
        assert_eq!(server.requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn times_out_stalled_requests() {
        let server = serve(|_| {
            TestResponse::new(200, "late")
                .header("content-type", "text/plain")
                .delay(Duration::from_secs(5))
        })
        .await;
        let input = WebFetchInput {
            url: format!("{}/slow", server.base),
            format: Format::Text,
            timeout_seconds: Some(0.15),
        };
        assert_eq!(fetch(&input, &|_: &str| Ok(())).await.unwrap_err(), "Request timed out");
    }

    #[tokio::test]
    async fn tool_execute_strips_fragment_validates_before_transport_and_fetches() {
        let server = serve(|request| {
            if request.path == "/forbidden" {
                TestResponse::new(403, "forbidden")
            } else {
                TestResponse::new(200, "hello").header("content-type", "text/plain")
            }
        })
        .await;
        let ctx = test_context();
        let tool = WebFetchTool;

        let invalid = tool
            .execute(&ctx, json!({"url": "file:///etc/passwd", "format": "text"}))
            .await
            .unwrap_err();
        assert!(matches!(invalid, ToolError::Message(message) if message == "URL must use http:// or https://"));
        assert_eq!(server.requests.lock().unwrap().len(), 0);

        let credentials = tool
            .execute(&ctx, json!({"url": "https://user@example.com/", "format": "text"}))
            .await
            .unwrap_err();
        assert!(matches!(credentials, ToolError::Message(message) if message == "URL must not include credentials"));

        let ok = tool
            .execute(&ctx, json!({"url": format!("{}/page#top", server.base), "format": "text"}))
            .await
            .unwrap();
        assert_eq!(ok.content, "hello");
        assert_eq!(server.requests.lock().unwrap()[0].path, "/page");

        let forbidden = tool
            .execute(&ctx, json!({"url": format!("{}/forbidden#frag", server.base), "format": "text"}))
            .await
            .unwrap_err();
        assert!(matches!(forbidden, ToolError::Message(message) if message == format!("StatusCode: non 2xx status code (403 GET {}/forbidden)", server.base)));
    }

    fn test_context() -> ToolContext {
        ToolContext {
            workspace: std::env::temp_dir(),
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: jynuu_core::config::ReasoningEffort::default(),
            background: crate::background::BackgroundCommands::new(),
            session_id: None,
            cancel: tokio_util::sync::CancellationToken::new(),
            transport: None,
        }
    }
}
