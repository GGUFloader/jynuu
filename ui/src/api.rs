//! REST and WebSocket clients.
//!
//! The UI is served by the same origin as the API, so every URL is relative.
//! That is what lets the Tauri window and a browser tab run the identical code
//! with no injected base URL and no second contract.

use jynuu_protocol::{ClientEvent, ServerEvent};
use futures::{SinkExt, StreamExt};
use gloo_net::http::Request;
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::cell::RefCell;
use wasm_bindgen_futures::spawn_local;

type Socket = gloo_net::websocket::futures::WebSocket;
type Sink = futures::stream::SplitSink<Socket, gloo_net::websocket::Message>;

thread_local! {
    static WRITER: std::rc::Rc<RefCell<Option<Sink>>> =
        std::rc::Rc::new(RefCell::new(None));
}

pub fn origin() -> String {
    web_sys::window()
        .and_then(|window| window.location().origin().ok())
        .unwrap_or_else(|| "http://127.0.0.1:8731".to_string())
}

fn websocket_url() -> String {
    let Some(window) = web_sys::window() else {
        return "ws://127.0.0.1:8731/ws".to_string();
    };
    let location = window.location();
    let protocol = location.protocol().unwrap_or_else(|_| "http:".into());
    let scheme = if protocol == "https:" { "wss" } else { "ws" };
    let host = location.host().unwrap_or_else(|_| "127.0.0.1:8731".into());
    format!("{scheme}://{host}/ws")
}

/// Shorten a string for display, at a character boundary, with a marker.
///
/// Public because a summary line built in the store needs the same rule as an
/// error message built here: two clips with two ellipses is how a UI starts
/// saying "..." and "…" for the same thing.
pub fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    text.chars().take(max).collect::<String>() + "..."
}

/// The server answers a refusal as `{"error": "..."}`. A reader needs that
/// sentence, not the status code and the JSON around it - and clipping the raw
/// body cut the useful part off.
fn error_message(status: u16, body: &str) -> String {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(message) = value.get("error").and_then(|error| error.as_str()) {
            if !message.trim().is_empty() {
                return message.trim().to_string();
            }
        }
    }
    let body = body.trim();
    if body.is_empty() {
        format!("The request failed (status {status}).")
    } else {
        clip(body, 600)
    }
}

pub async fn get<T: DeserializeOwned>(path: &str) -> Result<T, String> {
    let response = Request::get(&format!("{}{path}", origin()))
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if !response.ok() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        return Err(error_message(status, &text));
    }
    response.json::<T>().await.map_err(|error| error.to_string())
}

pub async fn post<B: Serialize, T: DeserializeOwned>(path: &str, body: &B) -> Result<T, String> {
    let response = Request::post(&format!("{}{path}", origin()))
        .json(body)
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if !response.ok() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        return Err(error_message(status, &text));
    }
    response.json::<T>().await.map_err(|error| error.to_string())
}

pub async fn delete<T: DeserializeOwned>(path: &str) -> Result<T, String> {
    let response = Request::delete(&format!("{}{path}", origin()))
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if !response.ok() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        return Err(error_message(status, &text));
    }
    response.json::<T>().await.map_err(|error| error.to_string())
}

/// A raw file body as text. `/api/files/raw` states its own media type and
/// refuses anything a browser would execute, so this is safe to show.
pub async fn get_text(path: &str) -> Result<String, String> {
    let response = Request::get(&format!("{}{path}", origin()))
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if !response.ok() {
        return Err(format!("{} {}", response.status(), response.status_text()));
    }
    response.text().await.map_err(|error| error.to_string())
}

/// Open the socket, forward every event, and keep the write half so `send` can
/// reach the same connection. Reconnects with a short backoff: a backend
/// restart during development is normal, and a dead composer is not.
pub fn start_socket(mut on_event: impl FnMut(ServerEvent) + 'static) {
    spawn_local(async move {
        loop {
            let socket = match Socket::open(&websocket_url()) {
                Ok(socket) => socket,
                Err(_) => {
                    on_event(ServerEvent::Error {
                        message: "Waiting for the backend...".to_string(),
                    });
                    gloo_timers::future::TimeoutFuture::new(1_000).await;
                    continue;
                }
            };
            let (write, mut read) = socket.split();
            WRITER.with(|slot| {
                *slot.borrow_mut() = Some(write);
            });
            on_event(ServerEvent::Pong {
                ts: 1.0,
            });
            while let Some(message) = read.next().await {
                match message {
                    Ok(gloo_net::websocket::Message::Text(text)) => {
                        if let Ok(event) = serde_json::from_str::<ServerEvent>(&text) {
                            on_event(event);
                        }
                    }
                    Ok(gloo_net::websocket::Message::Bytes(bytes)) => {
                        if let Ok(text) = String::from_utf8(bytes) {
                            if let Ok(event) = serde_json::from_str::<ServerEvent>(&text) {
                                on_event(event);
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            WRITER.with(|slot| {
                *slot.borrow_mut() = None;
            });
            on_event(ServerEvent::Error {
                message: "The connection to the backend closed. Reconnecting...".to_string(),
            });
            gloo_timers::future::TimeoutFuture::new(1_200).await;
        }
    });
}

/// Send one client event. A closed socket drops it rather than queueing into a
/// dead connection: the transcript already says the link is down.
/// Tell the server which document the reading pane has open. The tools that
/// take an optional path resolve "this document" against it.
pub fn focus_document(path: &str) {
    send(ClientEvent::DocumentFocus {
        path: path.to_string(),
        anchor: None,
    });
}

pub fn send(event: ClientEvent) {
    let Ok(text) = serde_json::to_string(&event) else {
        return;
    };
    let cell = WRITER.with(std::rc::Rc::clone);
    spawn_local(async move {
        // The sink is borrowed only for the duration of one send, and a
        // re-entrant send during the await drops rather than panics.
        let Ok(mut guard) = cell.try_borrow_mut() else {
            return;
        };
        if let Some(writer) = guard.as_mut() {
            let _ = writer
                .send(gloo_net::websocket::Message::Text(text))
                .await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_keeps_the_servers_own_sentence() {
        let message = error_message(400, r#"{"error":"model error: needs more RAM"}"#);
        assert_eq!(message, "model error: needs more RAM");
    }

    #[test]
    fn a_body_that_is_not_json_is_kept_as_it_came() {
        assert_eq!(error_message(500, "boom"), "boom");
        assert_eq!(error_message(502, ""), "The request failed (status 502).");
    }
}
