//! Port of OpenCode `plugin/websearch/mcp.ts` (with the bounded response
//! reader from `tool/http-body.ts`).
//!
//! MCP providers speak JSON-RPC over plain JSON or SSE. Only a message with
//! an `id` and no `method` answers a `tools/call`; notifications and server
//! requests that arrive ahead of it on the same stream are skipped. Bodies are
//! capped at `MAX_RESPONSE_BYTES` and every request has a 25 second timeout.

use serde_json::Value;
use std::time::Duration;

pub const MAX_RESPONSE_BYTES: usize = 256 * 1024;
pub const REQUEST_TIMEOUT_SECONDS: u64 = 25;
pub const DEFAULT_ACCEPT: &str = "application/json, text/event-stream";

/// Failure causes the service and the tool classify:
/// - `Http`: `HttpClientError` from `filterStatusOk`, carrying the response
///   status and `Retry-After` header (the service fails over on 429/402/432).
/// - `Tool`: `WebSearchMcp.ToolError` from a 200 response with `isError`.
/// - `Message`: any other error (timeout, oversized body, JSON-RPC error,
///   schema decode, transport failure).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WebSearchError {
    Http { status: u16, retry_after: Option<String> },
    Tool { message: String },
    Message(String),
}

impl std::fmt::Display for WebSearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Http { status, .. } => write!(f, "HTTP {status}"),
            Self::Tool { message } => write!(f, "{message}"),
            Self::Message(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for WebSearchError {}

#[derive(Debug, Clone, PartialEq)]
pub enum ExtractedResult {
    Result(Value),
    Error(String),
}

/// `extractResult`: parse a plain JSON body, otherwise scan it as SSE events
/// and take the first response message.
pub fn extract_result(body: &str) -> Option<ExtractedResult> {
    fn parse(payload: &str) -> Option<ExtractedResult> {
        let trimmed = payload.trim();
        if !trimmed.starts_with('{') {
            return None;
        }
        let message: Value = serde_json::from_str(trimmed).ok()?;
        let object = message.as_object()?;
        if !object.contains_key("id") || object.contains_key("method") {
            return None;
        }
        if let Some(error) = object.get("error") {
            if let Some(error_object) = error.as_object() {
                let message = error_object
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("MCP request failed")
                    .to_string();
                return Some(ExtractedResult::Error(message));
            }
        }
        let result = object.get("result")?;
        Some(ExtractedResult::Result(result.clone()))
    }

    if let Some(response) = parse(body) {
        return Some(response);
    }
    let mut response: Option<ExtractedResult> = None;
    let mut parser = SseParser::default();
    parser.feed(&format!("{body}\n\n"), &mut |data| {
        if response.is_none() {
            response = parse(data);
        }
    });
    response
}

/// The event/data line parsing of Effect's `makeParser` in `encoding/Sse.ts`.
/// `extractResult` only consumes `Event` messages and only cares about their
/// `data` payload.
#[derive(Default)]
struct SseParser {
    data: String,
}

impl SseParser {
    fn feed<F: FnMut(&str)>(&mut self, chunk: &str, on_event: &mut F) {
        // Empty chunks must not consume the leading BOM check; the parser is
        // fed exactly once here.
        let chunk = chunk.strip_prefix('\u{feff}').unwrap_or(chunk);
        let chars: Vec<char> = chunk.chars().collect();
        let mut position = 0usize;
        let mut discard_trailing_newline = false;
        while position < chars.len() {
            if discard_trailing_newline {
                discard_trailing_newline = false;
                if chars[position] == '\n' {
                    position += 1;
                    continue;
                }
            }
            let mut line_end = position;
            while line_end < chars.len() && chars[line_end] != '\r' && chars[line_end] != '\n' {
                line_end += 1;
            }
            if line_end == chars.len() {
                // An unterminated trailing line stays pending in Effect's
                // parser; `feed` is always called with "\n\n" appended.
                break;
            }
            discard_trailing_newline = chars[line_end] == '\r';
            let line: String = chars[position..line_end].iter().collect();
            self.parse_line(&line, on_event);
            position = line_end + 1;
        }
    }

    fn parse_line<F: FnMut(&str)>(&mut self, line: &str, on_event: &mut F) {
        if line.is_empty() {
            let data = std::mem::take(&mut self.data);
            if !data.is_empty() {
                let event_data = &data[..data.len() - 1];
                on_event(event_data);
            }
            return;
        }
        let (field, value) = match line.find(':') {
            Some(colon) => {
                let field = &line[..colon];
                let rest = &line[colon + 1..];
                (field, rest.strip_prefix(' ').unwrap_or(rest))
            }
            None => (line, ""),
        };
        if field == "data" {
            self.data.push_str(value);
            self.data.push('\n');
        }
    }
}

pub fn parse_response<T>(
    body: &str,
    decode: impl FnOnce(&Value) -> Result<T, String>,
) -> Result<Option<T>, WebSearchError> {
    let Some(extracted) = extract_result(body) else {
        return Ok(None);
    };
    match extracted {
        ExtractedResult::Error(message) => Err(WebSearchError::Message(message)),
        ExtractedResult::Result(value) => decode(&value).map(Some).map_err(WebSearchError::Message),
    }
}

/// `postJson`: JSON body, explicit accept header, extra headers.
pub fn post_json(
    client: &reqwest::Client,
    url: &str,
    body: &Value,
    headers: &[(&str, String)],
    accept: &str,
) -> reqwest::RequestBuilder {
    let mut request = client.post(url).header(reqwest::header::ACCEPT, accept);
    for (name, value) in headers {
        request = request.header(*name, value);
    }
    request.json(body)
}

/// `filterStatusOk` failure: status plus `Retry-After` for the failover policy.
pub fn status_error(response: &reqwest::Response) -> WebSearchError {
    WebSearchError::Http {
        status: response.status().as_u16(),
        retry_after: response
            .headers()
            .get("retry-after")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string),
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

/// `readBody` / `collectBoundedResponseBody`: reject declared or streamed
/// bodies over `MAX_RESPONSE_BYTES`.
pub async fn read_body(
    mut response: reqwest::Response,
    label: &str,
) -> Result<Vec<u8>, WebSearchError> {
    let too_large = || {
        WebSearchError::Message(format!(
            "{label} response exceeded {MAX_RESPONSE_BYTES} bytes"
        ))
    };
    let declared = response
        .headers()
        .get(reqwest::header::CONTENT_LENGTH)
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
            Err(error) => return Err(WebSearchError::Message(error.to_string())),
        }
    }
    Ok(body)
}

/// Run `future` with the `withTimeout` rule: 25 seconds, message
/// `${label} request timed out`.
pub async fn with_timeout<T>(
    label: &str,
    duration: Duration,
    future: impl std::future::Future<Output = Result<T, WebSearchError>>,
) -> Result<T, WebSearchError> {
    match tokio::time::timeout(duration, future).await {
        Ok(result) => result,
        Err(_) => Err(WebSearchError::Message(format!(
            "{label} request timed out"
        ))),
    }
}

struct ToolStatus {
    is_error: bool,
    texts: Vec<String>,
}

fn decode_tool_status(value: &Value) -> Result<ToolStatus, String> {
    let object = value
        .as_object()
        .ok_or_else(|| "MCP response was not an object".to_string())?;
    let is_error = match object.get("isError") {
        None => false,
        Some(Value::Bool(value)) => *value,
        Some(_) => return Err("MCP response isError was not a boolean".to_string()),
    };
    let texts = match object.get("content") {
        None => Vec::new(),
        Some(Value::Array(items)) => {
            let mut texts = Vec::new();
            for item in items {
                let item = item
                    .as_object()
                    .ok_or_else(|| "MCP response content item was not an object".to_string())?;
                match item.get("text") {
                    None => {}
                    Some(Value::String(text)) => texts.push(text.clone()),
                    Some(_) => return Err("MCP response content text was not a string".to_string()),
                }
            }
            texts
        }
        Some(_) => return Err("MCP response content was not an array".to_string()),
    };
    Ok(ToolStatus { is_error, texts })
}

/// `WebSearchMcp.call`: JSON-RPC `tools/call`, bounded body, timeout, MCP
/// tool-error detection and output decode.
pub async fn call<T>(
    client: &reqwest::Client,
    url: &str,
    tool: &str,
    arguments: Value,
    headers: &[(&str, String)],
    timeout: Duration,
    decode: impl FnOnce(&Value) -> Result<T, String>,
) -> Result<Option<T>, WebSearchError> {
    let body = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": tool, "arguments": arguments },
    });
    with_timeout(tool, timeout, async {
        let response = post_json(client, url, &body, headers, DEFAULT_ACCEPT)
            .send()
            .await
            .map_err(|error| WebSearchError::Message(error.to_string()))?;
        if !response.status().is_success() {
            return Err(status_error(&response));
        }
        let bytes = read_body(response, tool).await?;
        let text = String::from_utf8_lossy(&bytes);
        let Some(extracted) = extract_result(&text) else {
            return Ok(None);
        };
        let value = match extracted {
            ExtractedResult::Error(message) => {
                return Err(WebSearchError::Message(message));
            }
            ExtractedResult::Result(value) => value,
        };
        let status = decode_tool_status(&value).map_err(WebSearchError::Message)?;
        if status.is_error {
            let message = status
                .texts
                .into_iter()
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            let message = if message.is_empty() {
                format!("{tool} returned an error")
            } else {
                message
            };
            return Err(WebSearchError::Tool { message });
        }
        decode(&value).map(Some).map_err(WebSearchError::Message)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn decode_value(value: &Value) -> Result<String, String> {
        value
            .get("value")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| "missing value".to_string())
    }

    #[test]
    fn reads_compact_and_multiline_sse_data_fields_as_complete_responses() {
        let compact = "data:{\"id\":1,\"result\":{\"value\":\"compact\"}}\n\n";
        let multiline =
            "event: message\r\ndata: {\"id\":1,\r\ndata:\"result\":{\"value\":\"split\"}}\r\n\r\n";
        assert_eq!(
            parse_response(compact, decode_value).unwrap(),
            Some("compact".to_string())
        );
        assert_eq!(
            parse_response(multiline, decode_value).unwrap(),
            Some("split".to_string())
        );
        assert_eq!(
            parse_response(compact.trim_end(), decode_value).unwrap(),
            Some("compact".to_string())
        );
    }

    #[test]
    fn skips_notifications_and_requests_ahead_of_the_response() {
        let events = |messages: Vec<Value>| {
            messages
                .into_iter()
                .map(|message| format!("event: message\ndata: {message}\n\n"))
                .collect::<String>()
        };
        let body = events(vec![
            json!({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "searching"}}),
            json!({"jsonrpc": "2.0", "id": 7, "method": "ping"}),
            json!({"jsonrpc": "2.0", "id": 1, "result": {"value": "found"}}),
        ]);
        assert_eq!(
            parse_response(&body, decode_value).unwrap(),
            Some("found".to_string())
        );
        let error = parse_response(
            &events(vec![json!({
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -32000, "message": "quota exceeded"}
            })]),
            decode_value,
        )
        .unwrap_err();
        assert_eq!(error, WebSearchError::Message("quota exceeded".to_string()));
    }

    #[test]
    fn falls_back_to_a_generic_message_for_errors_without_a_string_message() {
        let body = "data: {\"id\":1,\"error\":{\"code\":-32000}}\n\n";
        let error = parse_response(body, decode_value).unwrap_err();
        assert_eq!(error, WebSearchError::Message("MCP request failed".to_string()));
    }

    #[test]
    fn accepts_plain_json_bodies_and_ignores_non_objects() {
        let plain = json!({"jsonrpc": "2.0", "id": 1, "result": {"value": "plain"}}).to_string();
        assert_eq!(
            parse_response(&plain, decode_value).unwrap(),
            Some("plain".to_string())
        );
        assert_eq!(parse_response("[1,2]", decode_value).unwrap(), None);
        assert_eq!(parse_response("", decode_value).unwrap(), None);
        assert_eq!(
            parse_response("{\"id\":1,\"method\":\"x\",\"result\":{}}", decode_value).unwrap(),
            None
        );
        assert_eq!(parse_response("{\"jsonrpc\":\"2.0\",\"result\":{}}", decode_value).unwrap(), None);
    }

    #[test]
    fn strips_a_leading_bom_and_handles_cr_line_endings() {
        let body = "\u{feff}data: {\"id\":1,\"result\":{\"value\":\"bom\"}}\r\r";
        assert_eq!(
            parse_response(body, decode_value).unwrap(),
            Some("bom".to_string())
        );
    }

    #[test]
    fn parses_content_length_like_parse_int() {
        assert_eq!(parse_content_length("123"), Some(123));
        assert_eq!(parse_content_length(" 42abc"), Some(42));
        assert_eq!(parse_content_length("-1"), None);
        assert_eq!(parse_content_length("abc"), None);
        assert_eq!(parse_content_length("999999999999999999999999"), None);
    }
}
