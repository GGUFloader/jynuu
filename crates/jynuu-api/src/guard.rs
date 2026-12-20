//! Who is allowed to talk to this server.
//!
//! The backend can run shell commands, load a model and repoint the agent's
//! workspace, and it listens on loopback with no authentication. Loopback is
//! not a boundary: every web page the user has open can reach `127.0.0.1`, and
//! the browser will happily attach the user's cookies and run the request. The
//! page is the confused deputy, and the server used to be the one that obeyed.
//!
//! CORS headers alone do not fix this, and that is the trap worth naming. CORS
//! governs whether the *response* may be read; a "simple" request - a `POST`
//! with a form or text body - is sent to the server whether or not the origin
//! is allowed, and only the read is blocked afterwards. `POST /api/shutdown`
//! has already happened by then. So the check is made here, on the request,
//! before the handler runs, and the answer is a refusal rather than a header.
//!
//! Two headers carry the answer:
//!
//! * `Origin` - what the browser says the calling page is. Absent for a
//!   same-origin `GET`, present on every cross-origin request and on every
//!   WebSocket handshake. Absent entirely for `curl` and the test suite, which
//!   is fine: a request with no `Origin` is not a browser being tricked.
//! * `Host` - what the browser says it connected to. A DNS-rebinding attack
//!   resolves `evil.example` to `127.0.0.1`; the `Origin` then looks like a
//!   loopback page, and only `Host: evil.example` gives the game away.
//!
//! A WebSocket handshake is not subject to CORS at all, so `/ws` needs this
//! check more than any other route does.

use axum::extract::Request;
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;

/// A hostname that can only be reached from this machine. These are the only
/// origins a page may legitimately have and still be talking to us.
///
/// The host is parsed as an address rather than matched as text. A prefix test
/// is a hole: `127.0.0.1.evil.example` starts with `127.`, is a name the
/// attacker controls, and resolves wherever they point it.
fn is_loopback_host(host: &str) -> bool {
    let name = strip_port(host.trim());
    // A trailing dot is the same name: "localhost." is a valid FQDN.
    let name = name.strip_suffix('.').unwrap_or(name);
    let name = name.trim_start_matches('[').trim_end_matches(']');
    if name.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match name.parse::<std::net::IpAddr>() {
        Ok(address) => address.is_loopback(),
        // Not an address and not "localhost", so it is a name we do not serve.
        Err(_) => false,
    }
}

/// Remove a `:port` suffix, leaving an IPv6 literal intact.
///
/// A bare IPv6 address is full of colons, so counting them is the only way to
/// tell `::1` (no port) from `[::1]:8731`. The bracketed form is unambiguous;
/// the bare form has more than one colon and is left alone.
fn strip_port(host: &str) -> &str {
    if let Some(closed) = host.rfind(']') {
        // `[::1]:8731` -> `::1`; `[::1]` -> `::1`.
        return host[1..closed].trim_start_matches('[');
    }
    match host.rsplit_once(':') {
        Some((name, port))
            if !port.is_empty()
                && port.bytes().all(|b| b.is_ascii_digit())
                && !name.contains(':') =>
        {
            name
        }
        _ => host,
    }
}

/// The host part of an `Origin` (`scheme://host[:port]`) or a `Host` header.
fn host_of(value: &str) -> Option<&str> {
    let rest = match value.split_once("://") {
        Some((_scheme, rest)) => rest,
        // A `Host` header has no scheme.
        None => value,
    };
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    if host.is_empty() {
        None
    } else {
        Some(host)
    }
}

/// The reason a request is refused, or `None` when it may proceed.
pub fn refusal(headers: &HeaderMap) -> Option<&'static str> {
    // A cross-origin request, and every WebSocket handshake, carries `Origin`.
    if let Some(origin) = headers.get(axum::http::header::ORIGIN) {
        let Ok(origin) = origin.to_str() else {
            return Some("the Origin header is not valid text");
        };
        // Tauri's webview and a file:// page send an opaque "null" origin.
        // Refusing it is correct: a sandboxed iframe on any site sends "null"
        // too, so it is not evidence of anything.
        let Some(host) = host_of(origin) else {
            return Some("this origin is not allowed");
        };
        if !is_loopback_host(host) {
            return Some("this origin is not allowed");
        }
    }
    // The Host header must name loopback. Without this, a name that resolves
    // to 127.0.0.1 passes the Origin check above while being a remote page.
    if let Some(host) = headers.get(axum::http::header::HOST) {
        let Ok(host) = host.to_str() else {
            return Some("the Host header is not valid text");
        };
        if !is_loopback_host(host) {
            return Some("this host is not allowed");
        }
    }
    None
}

/// Refuse a request that did not come from a page this app served.
pub async fn guard(request: Request, next: Next) -> Response {
    if let Some(reason) = refusal(request.headers()) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": reason })),
        )
            .into_response();
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn headers(origin: Option<&str>, host: Option<&str>) -> HeaderMap {
        let mut headers = HeaderMap::new();
        if let Some(origin) = origin {
            headers.insert(
                axum::http::header::ORIGIN,
                HeaderValue::from_str(origin).unwrap(),
            );
        }
        if let Some(host) = host {
            headers.insert(
                axum::http::header::HOST,
                HeaderValue::from_str(host).unwrap(),
            );
        }
        headers
    }

    #[test]
    fn the_app_and_a_local_tab_are_allowed() {
        for origin in [
            "http://127.0.0.1:8731",
            "http://localhost:8731",
            "http://127.0.0.1:55123",
            "http://[::1]:8731",
        ] {
            assert_eq!(
                refusal(&headers(Some(origin), Some("127.0.0.1:8731"))),
                None,
                "{origin} is this app"
            );
        }
    }

    #[test]
    fn a_page_on_another_site_is_refused() {
        for origin in [
            "https://evil.example",
            "http://evil.example",
            "https://127.0.0.1.evil.example",
            "https://localhost.evil.example",
            "null",
        ] {
            assert!(
                refusal(&headers(Some(origin), Some("127.0.0.1:8731"))).is_some(),
                "{origin} must not reach a server that runs commands"
            );
        }
    }

    #[test]
    fn a_rebound_host_is_refused_even_though_its_origin_looks_local() {
        // The page is served from a name that resolves to 127.0.0.1, so its
        // Origin is not a loopback name - but if the attacker also forged that,
        // the Host header still names the domain they control.
        assert!(
            refusal(&headers(Some("http://127.0.0.1:8731"), Some("evil.example"))).is_some(),
            "a request addressed to a name we do not serve is refused"
        );
    }

    #[test]
    fn a_request_with_no_browser_headers_is_allowed() {
        // curl, the test suite, and a same-origin GET send neither header.
        assert_eq!(refusal(&headers(None, None)), None);
        assert_eq!(refusal(&headers(None, Some("127.0.0.1:8731"))), None);
    }

    #[test]
    fn a_loopback_host_is_read_with_and_without_a_port() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.0.0.1:8731"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("localhost:8731"));
        assert!(is_loopback_host("LocalHost:8731"));
        assert!(is_loopback_host("localhost."));
        assert!(is_loopback_host("[::1]:8731"));
        assert!(is_loopback_host("[::1]"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("127.5.4.3:1"));
        assert!(!is_loopback_host("evil.example"));
        assert!(!is_loopback_host("10.0.0.1"));
        assert!(!is_loopback_host("192.168.1.5:8731"));
        assert!(!is_loopback_host("0.0.0.0"));
    }

    /// The hole a prefix test leaves: a name the attacker controls that merely
    /// begins with a loopback address.
    #[test]
    fn a_name_that_only_starts_with_a_loopback_address_is_not_loopback() {
        for host in [
            "127.0.0.1.evil.example",
            "localhost.evil.example",
            "127.0.0.1.evil.example:8731",
            "localhost-evil.example",
            "notlocalhost",
        ] {
            assert!(
                !is_loopback_host(host),
                "{host} is a name someone else controls"
            );
        }
    }

    /// A port is stripped only when it is really a port. A bare IPv6 literal
    /// has colons that are part of the address.
    #[test]
    fn a_port_is_stripped_without_damaging_an_ipv6_literal() {
        assert_eq!(strip_port("127.0.0.1:8731"), "127.0.0.1");
        assert_eq!(strip_port("127.0.0.1"), "127.0.0.1");
        assert_eq!(strip_port("[::1]:8731"), "::1");
        assert_eq!(strip_port("[::1]"), "::1");
        assert_eq!(strip_port("::1"), "::1");
        assert_eq!(strip_port("localhost:8731"), "localhost");
    }

    #[test]
    fn a_host_is_read_out_of_a_full_origin() {
        assert_eq!(host_of("http://127.0.0.1:8731"), Some("127.0.0.1:8731"));
        assert_eq!(host_of("https://evil.example/path"), Some("evil.example"));
        assert_eq!(host_of("127.0.0.1:8731"), Some("127.0.0.1:8731"));
        assert_eq!(host_of("null"), Some("null"));
    }
}
