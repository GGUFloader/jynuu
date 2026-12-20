//! The HTTP and WebSocket surface: what the UI talks to.
//!
//! The Rust app serves the UI it was built with, so the Tauri window is a thin
//! shell over `http://127.0.0.1:<port>`. That keeps one origin, one API, and no
//! IPC bridge to keep in sync with a second contract.

pub mod context_control;
pub mod download;
pub mod feedback;
pub mod guard;
pub mod recorder;
pub mod routes;
pub mod state;
pub mod ws;

use axum::extract::State;
use axum::http::{StatusCode, Uri};
use axum::middleware;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use jynuu_core::config::AppConfig;
use jynuu_store::SessionStore;
use std::sync::Arc;

pub use state::AppState;

pub fn create_app(config: AppConfig) -> Arc<AppState> {
    let db_path = config.data_dir.join("sessions.db");
    let store = SessionStore::open(&db_path)
        .or_else(|_| SessionStore::in_memory())
        .expect("a session store must open");
    // Sessions that never received a message are not conversations. `run_turn`
    // now writes the question before anything can refuse it, so new ones are
    // not created; this clears the ones that predate that.
    let _ = store.delete_empty_sessions();
    let state = AppState::new(config, store);
    // A background command outlives the turn that started it, so something has
    // to resume its session when it settles. The hook needs the finished state.
    state.install_background_hooks();
    state
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .merge(routes::router())
        .route("/ws", get(ws::upgrade))
        .fallback(serve_ui)
        // No CORS layer on purpose. A permissive one advertised every route to
        // every site; the guard below refuses a foreign origin outright, which
        // is the stronger of the two and the only one that stops the request
        // rather than the read of its response.
        .layer(middleware::from_fn(guard::guard))
        .with_state(state)
}

/// Serve the built UI, with the SPA fallback. A path with an extension that
/// does not exist is a 404; anything else is `index.html`, so a deep link
/// reaches the app rather than a directory listing.
async fn serve_ui(State(state): State<Arc<AppState>>, uri: Uri) -> Response {
    let dist = &state.config.ui_dist;
    let path = uri.path().trim_start_matches('/');
    if !dist.is_dir() {
        return Html(missing_ui_page()).into_response();
    }
    // The fallback is for navigation only. A deep link is a path a person can
    // type - no extension, not under /api - and gets index.html so the app can
    // route it. Anything else is a missing file, and answering 200 with the
    // app's HTML made a typo like /api/status look like a working endpoint.
    let navigation = path != "api" && !path.starts_with("api/") && !path.contains('.');

    let candidate = if path.is_empty() {
        dist.join("index.html")
    } else {
        dist.join(path)
    };
    let dist_abs = dist.canonicalize().unwrap_or_else(|_| dist.clone());
    let resolved = candidate
        .canonicalize()
        .ok()
        .filter(|resolved| resolved.starts_with(&dist_abs) && resolved.is_file());

    let Some(resolved) = resolved else {
        if !navigation {
            return (StatusCode::NOT_FOUND, "not found").into_response();
        }
        return match tokio::fs::read(dist.join("index.html")).await {
            Ok(bytes) => Html(String::from_utf8_lossy(&bytes).to_string()).into_response(),
            Err(_) => Html(missing_ui_page()).into_response(),
        };
    };

    match tokio::fs::read(&resolved).await {
        Ok(bytes) => {
            let media_type = media_type_for(&resolved);
            let mut response = bytes.into_response();
            response.headers_mut().insert(
                axum::http::header::CONTENT_TYPE,
                axum::http::HeaderValue::from_static(media_type),
            );
            response
        }
        Err(error) => (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response(),
    }
}

fn media_type_for(path: &std::path::Path) -> &'static str {
    match path
        .extension()
        .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
        .as_str()
    {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "wasm" => "application/wasm",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    }
}

fn missing_ui_page() -> String {
    format!(
        "<!doctype html><meta charset=\"utf-8\"><title>{app}</title>\
         <style>body{{font-family:system-ui;max-width:38rem;margin:4rem auto;padding:0 1.5rem;\
         line-height:1.6;color:#1f2933}}code{{background:#eef2f6;padding:.15rem .35rem;\
         border-radius:.25rem}}</style>\
         <h1>{app}</h1>\
         <p>The backend is running, but the UI has not been built yet.</p>\
         <p>Build it with <code>trunk build --release</code> in <code>ui/</code>, then reload.</p>\
         <p>This page is served by the Rust backend at <code>GET /</code>.</p>",
        app = jynuu_core::config::APP_NAME
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use axum::body::to_bytes;

    /// A temp journal with a tiny built UI: one page and one asset.
    fn app_with_ui() -> (Arc<AppState>, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!("jynuu-ui-{}", uuid::Uuid::new_v4()));
        let dist = root.join("dist");
        std::fs::create_dir_all(&dist).unwrap();
        std::fs::write(dist.join("index.html"), "<html>loader app</html>").unwrap();
        std::fs::write(dist.join("app.css"), "body{}").unwrap();
        let mut config = AppConfig::from_env();
        config.data_dir = root.join("data");
        config.workspace = root.join("work");
        config.ui_dist = dist;
        let state = create_app(config);
        (state, root)
    }

    async fn request(state: Arc<AppState>, path: &str) -> (StatusCode, String) {
        let uri: Uri = path.parse().expect("a valid uri");
        let response = serve_ui(State(state), uri).await;
        let status = response.status();
        let body = to_bytes(response.into_body(), 1_000_000)
            .await
            .expect("a readable body");
        (status, String::from_utf8_lossy(&body).to_string())
    }

    #[tokio::test]
    async fn an_unknown_api_path_and_a_missing_asset_are_not_the_app() {
        let (state, root) = app_with_ui();
        let (status, body) = request(state.clone(), "/api/status").await;
        assert_eq!(status, StatusCode::NOT_FOUND, "an unserved API path is not a route");
        assert!(!body.contains("loader app"), "{body}");

        let (status, body) = request(state.clone(), "/nope.png").await;
        assert_eq!(status, StatusCode::NOT_FOUND, "a missing asset is not a page");
        assert!(!body.contains("loader app"), "{body}");

        drop(state);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_deep_link_and_an_existing_asset_are_served() {
        let (state, root) = app_with_ui();
        let (status, body) = request(state.clone(), "/sessions/ses_123").await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("loader app"), "a deep link reaches the app");

        let (status, body) = request(state.clone(), "/app.css").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, "body{}", "a real asset is served as itself");

        drop(state);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_ui_media_types_are_stated_not_sniffed() {
        assert_eq!(
            media_type_for(std::path::Path::new("app.wasm")),
            "application/wasm"
        );
        assert_eq!(
            media_type_for(std::path::Path::new("index.html")),
            "text/html; charset=utf-8"
        );
    }

    /// Drive the real router, so the guard is proven to be wired in rather than
    /// proven to exist. A route that mutates is the one worth checking: the
    /// page does not need to read the answer to do the damage.
    async fn call(state: Arc<AppState>, path: &str, origin: &str) -> StatusCode {
        use tower::ServiceExt;
        let request = axum::http::Request::builder()
            .method("POST")
            .uri(path)
            .header(axum::http::header::ORIGIN, origin)
            .header(axum::http::header::HOST, "127.0.0.1:8731")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .body(axum::body::Body::from("{}"))
            .expect("a valid request");
        router(state)
            .oneshot(request)
            .await
            .expect("a response")
            .status()
    }

    #[tokio::test]
    async fn a_foreign_page_cannot_reach_a_route_that_acts() {
        let (state, root) = app_with_ui();
        let status = call(state.clone(), "/api/shutdown", "https://evil.example").await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "a page on another site must not be able to stop this app"
        );
        drop(state);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn the_apps_own_page_still_reaches_the_api() {
        let (state, root) = app_with_ui();
        let status = call(state.clone(), "/api/shutdown", "http://127.0.0.1:8731").await;
        assert_ne!(
            status,
            StatusCode::FORBIDDEN,
            "the origin the window is served from is not refused"
        );
        drop(state);
        let _ = std::fs::remove_dir_all(&root);
    }
}
