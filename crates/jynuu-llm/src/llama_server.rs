//! The managed `llama-server` engine.
//!
//! The catalogue model runs on stock llama.cpp, so this port talks to a
//! stock `llama-server` instead of maintaining a fork and a patch set. The
//! server is a child process this app starts, watches, and kills on unload;
//! requests are streamed over its OpenAI-compatible `/v1/chat/completions`
//! endpoint.
//!
//! Why a child process rather than in-process FFI: the Rust bindings wrap
//! upstream llama.cpp through bindgen, which needs libclang at build time.
//! The server boundary keeps this buildable on a machine with a stock
//! toolchain, and it is the same engine the model card documents.

use crate::engine::{ChunkSink, InferenceEngine, StreamClock};
use crate::hardware::{kv_mb, HardwareProfile};
use crate::types::{
    next_engine_revision, ChatMessage, ChatReply, ChatRequest, ChatStats, CountError, CountMethod,
    EngineInfo, MeasuredRequest, Measurement, PreparedRequest, Purpose, StreamChunk, WindowInfo,
};
use async_trait::async_trait;
use jynuu_core::config::{AppConfig, THINK_BUDGET_CEILING, THINK_BUDGET_MESSAGE};
use jynuu_core::{identify_model, LoaderError, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::ffi::OsString;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

const HEALTH_TIMEOUT: Duration = Duration::from_secs(180);

/// The slowest decode this app will plan around, in tokens per second.
///
/// A slow CPU decode measured about 5 tok/s, so 3 is a floor with margin. It is
/// the rate a call's own token budget is costed at, which is what makes the
/// timeout follow the budget instead of contradicting it.
const FLOOR_TOKENS_PER_SECOND: f64 = 3.0;

/// Time a call is given for its prompt, on top of the time its output costs.
/// Prefill measured 241 tok/s, so a full 32k context is about 2 minutes.
const PROMPT_ALLOWANCE: Duration = Duration::from_secs(300);

/// How long a stream may go without a byte before it is treated as wedged
/// rather than slow.
///
/// The first chunk is the exception: nothing arrives until prefill is done, so
/// it gets its own, larger allowance. Every later chunk means the engine is
/// decoding, and 3 minutes of silence after that is a stuck engine, not a
/// thinking one - at the floor rate it is 540 tokens nobody received.
const STREAM_FIRST_CHUNK: Duration = Duration::from_secs(900);
const STREAM_STALL: Duration = Duration::from_secs(180);

const PID_FILE: &str = "llama-server.pid";

pub struct LlamaServerEngine {
    info: EngineInfo,
    base_url: String,
    child: Mutex<Option<Child>>,
    pid_file: PathBuf,
    client: reqwest::Client,
    /// A smaller context limit the server reported in a rejection, reconciled
    /// before the next call. Zero means "nothing reported".
    reported_limit: AtomicU32,
}

impl LlamaServerEngine {
    pub async fn launch(config: &AppConfig, model: &Path) -> Result<Self> {
        // llama.cpp does not understand the Windows verbatim prefix
        // (`\\?\C:\...`): it rewrites the separators to `/` and then fails to
        // open `\\?\C:/...`. Whatever form the path arrived in, the engine is
        // handed the readable one.
        let model = jynuu_core::config::plain_path(model);
        let model = model.as_path();
        let binary = find_llama_server(config).ok_or_else(|| {
            LoaderError::Model(
                "llama-server was not found. Put a stock llama.cpp build in \
                 ./bin, set JYNUU_LLAMA_SERVER to the executable, or run \
                 scripts/fetch-llama-server.ps1."
                    .to_string(),
            )
        })?;
        let port = free_port()?;
        // Before anything is spawned: can this machine hold this model at all?
        // A launch that spends its life in the page file is not a slow launch,
        // it is an unresponsive desktop, so the answer is no rather than yes.
        //
        // An MoE model is planned rather than merely sized: its experts are
        // 87.7% of the weights and are touched sparsely, so where they live is
        // the whole question. `plan` declines a dense model, and that is the
        // signal to fall through to the old gate, which is still right for it.
        let inventory = jynuu_core::tensors::read_inventory(model);
        let free_vram_mib = if config.cpu_only {
            // A CPU-only build does not read the card, so it does not ask
            // about it either.
            None
        } else {
            jynuu_core::gpu::nvidia_vram().map(|vram| {
                ((vram.total_gb - vram.used_gb).max(0.0) * 1024.0) as u64
            })
        };
        let measured = HardwareProfile::measure();
        let free_ram_mb = measured.map(|(_, free, _)| free).unwrap_or(0);
        let plan = match plan_launch(
            inventory.as_ref(),
            config.cpu_only,
            free_vram_mib,
            free_ram_mb,
            config.context,
            kv_mb,
        ) {
            Ok(plan) => plan,
            Err(no_plan) => {
                return Err(LoaderError::Model(no_plan.message(model)));
            }
        };
        if let Some(plan) = &plan {
            tracing::info!(
                "execution plan: {} layer(s) of experts on the host, {} MiB expert \
                 cache, mtp {}, streaming {}, context {}",
                plan.cpu_moe_layers,
                plan.moe_cache_mib,
                plan.draft_mtp,
                plan.stream_from_disk,
                plan.context,
            );
        }
        // A planned launch has already been fitted, and the old gate must not
        // run on top of it: that gate sizes a model by its whole file, so it
        // would refuse the very MoE the plan exists to run - 32.77 GiB of
        // weights against 17 GiB of free RAM, while the plan that ran at 38
        // tok/s held only the dense part. A dense model is still gated the old
        // way, because `plan` declined it and nothing else has an opinion.
        let hardware = match &plan {
            Some(plan) => HardwareProfile::for_machine(plan.context),
            None => HardwareProfile::for_model(model)
                .map_err(|shortfall| LoaderError::Model(shortfall.message(model)))?,
        };
        tracing::info!("engine sizing: {}", hardware.describe());
        let log_path = config.data_dir.join("llama-server.log");
        let pid_file = config.data_dir.join(PID_FILE);
        let _ = std::fs::create_dir_all(&config.data_dir);
        reap_orphan(&pid_file);
        note_launch(&log_path, model);
        let log = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)?;

        // The load mode stays at llama.cpp's default, which memory-maps the
        // weights: a turn pages in only what it decodes from, and Windows can
        // drop the rest under memory pressure. Nothing here may add `mlock`
        // (or `--load-mode mlock`, in builds that renamed the flag): pinning
        // 7 GiB of pages is the opposite of streaming, and a crash would leave
        // them pinned with no process left to release them.
        // Read once, at launch: the profile is what the thinking control and
        // the plan budget are sized from, and walking the GGUF header per turn
        // would be a 64 MiB read for an answer that cannot change while this
        // engine is alive. It is read *before* the command line because the
        // context the model was trained for is one of the numbers that line
        // depends on.
        let profile = jynuu_core::profile_for(model);
        let mut command = Command::new(&binary);
        // The desktop window is a GUI process with no console. A console child
        // spawned from it would open a visible black window of its own, so the
        // engine is created without one; its output already goes to the log.
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            command.creation_flags(CREATE_NO_WINDOW);
        }
        // `offload_layers` answers "do the weights fit in VRAM", which for the
        // 35B is no - and `-ngl 0` is the slowest thing this app can do with it.
        // A plan has already decided which layers go where, so its count is the
        // answer, and the experts it demotes are what makes a high `-ngl` safe.
        let layers = plan
            .as_ref()
            .map_or_else(|| offload_layers(config, model), |plan| plan.gpu_layers);
        command
            .args(engine_args_with(
                config,
                model,
                port,
                layers,
                &hardware,
                plan.as_ref(),
                profile.context_trained,
            ))
            .stdout(Stdio::from(log.try_clone()?))
            .stderr(Stdio::from(log))
            .stdin(Stdio::null());
        // A CPU-only run must not be able to reach a card even by accident, so
        // the child is told the machine has none. `--device none` stops
        // offloading inside llama.cpp; these stop the backends it would
        // otherwise initialise to get there.
        if config.cpu_only {
            for (key, value) in HIDDEN_DEVICE_ENV {
                command.env(key, value);
            }
        }
        let mut child = command.spawn().map_err(|error| {
            LoaderError::Model(format!("could not start {}: {error}", binary.display()))
        })?;
        let _ = std::fs::write(&pid_file, child.id().to_string());

        let base_url = format!("http://127.0.0.1:{port}");
        if let Err(error) = wait_until_healthy(&base_url, &mut child, &log_path).await {
            clear_pid(&pid_file, child.id());
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }

        let identity = identify_model(model);
        tracing::info!("model profile: {}", profile.describe());
        let window = window_info(
            config.context,
            hardware.context,
            profile.context_trained,
            next_engine_revision(),
        );
        let info = EngineInfo {
            backend: "llama-server".into(),
            model_path: model.display().to_string(),
            context: window.per_sequence,
            gpu_layers: layers,
            quant: identity
                .as_ref()
                .map(|i| i.quant.clone())
                .unwrap_or_else(|| "unknown".into()),
            base_url: Some(base_url.clone()),
            profile,
            window,
        };

        Ok(Self {
            info,
            base_url,
            child: Mutex::new(Some(child)),
            pid_file,
            client: reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(10))
                // No client-wide timeout: `reqwest`'s applies to the whole
                // response body, so a streamed answer was being cut off at a
                // wall-clock deadline that ignored how many tokens it had been
                // asked for. Each call sets its own - `call_timeout` for a
                // blocking one, a stall watchdog for a streamed one.
                .build()
                .map_err(|error| LoaderError::Model(error.to_string()))?,
            reported_limit: AtomicU32::new(0),
        })
    }

    fn body(&self, request: &ChatRequest, stream: bool) -> Value {
        chat_body(request, stream, &self.info.profile)
    }

    /// The window after any smaller limit the server reported in a rejection.
    fn reconciled_window(&self) -> WindowInfo {
        let mut window = self.info.window.clone();
        let reported = self.reported_limit.load(Ordering::Relaxed);
        if reported > 0 && reported < window.per_sequence {
            window.per_sequence = reported;
            window.fitted = window.fitted.min(reported);
        }
        window
    }

    /// Remember a smaller server limit so future calls are admitted against
    /// the capacity the server actually has, not the one it was launched with.
    fn note_reported_limit(&self, limit: u32) {
        if limit == 0 {
            return;
        }
        let previous = self.reconciled_window().per_sequence;
        if limit >= previous {
            return;
        }
        let mut current = self.reported_limit.load(Ordering::Relaxed);
        loop {
            let next = if current == 0 { limit } else { current.min(limit) };
            if next == current {
                break;
            }
            match self.reported_limit.compare_exchange_weak(
                current,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(seen) => current = seen,
            }
        }
        tracing::warn!(
            reported = limit,
            previous,
            "llama-server reported a smaller context limit; future calls use it"
        );
    }

    async fn post_body(
        &self,
        body: &Value,
        stream: bool,
        max_tokens: usize,
    ) -> Result<reqwest::Response> {
        let mut call = self
            .client
            .post(format!("{}/v1/chat/completions", self.base_url))
            .json(body);
        // A blocking call returns nothing until it is finished, so the only
        // bound available is the whole call. It is costed from the call's own
        // budget rather than a constant, because a constant is what made a
        // 16k-token answer unreachable: 900s is 7,650 tokens at the floor rate,
        // so the call was killed at half the tokens it had been allowed.
        //
        // A streamed call is bounded by `STREAM_STALL` instead, which is what
        // "still working" and "wedged" actually differ by.
        if !stream {
            call = call.timeout(call_timeout(max_tokens));
        }
        let response = call
            .send()
            .await
            .map_err(|error| LoaderError::Transport(format!("llama-server request failed: {error}")))?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            let error = server_error(status, &text);
            if matches!(error, LoaderError::InputContextExceeded(_)) {
                if let Some(limit) = reported_context_limit(&text) {
                    self.note_reported_limit(limit);
                }
            }
            return Err(error);
        }
        Ok(response)
    }

    async fn post(&self, request: &ChatRequest, stream: bool) -> Result<reqwest::Response> {
        let body = self.body(request, stream);
        self.post_body(&body, stream, request.max_tokens).await
    }

    async fn chat_with_body(
        &self,
        body: Value,
        max_tokens: usize,
        cancel: &CancellationToken,
    ) -> Result<ChatReply> {
        // A non-streaming call returns nothing until it is done, so the only
        // moment a Stop can be observed is while the request is in flight.
        // Dropping the response future closes the connection, and llama-server
        // stops generating the aborted slot instead of finishing 16k tokens.
        let response = tokio::select! {
            _ = cancel.cancelled() => return Err(LoaderError::Cancelled),
            response = self.post_body(&body, false, max_tokens) => response?,
        };
        let value: Value = tokio::select! {
            _ = cancel.cancelled() => return Err(LoaderError::Cancelled),
            value = response.json() => {
                value.map_err(|error| LoaderError::Model(error.to_string()))?
            }
        };
        let message = value
            .pointer("/choices/0/message")
            .cloned()
            .unwrap_or(Value::Null);
        let text = message
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let reasoning = message
            .get("reasoning_content")
            .or_else(|| message.get("reasoning"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let tokens = value
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| text.split_whitespace().count() as u64) as usize;
        let decode_tps = value
            .pointer("/timings/predicted_per_second")
            .and_then(Value::as_f64);
        Ok(ChatReply {
            text,
            reasoning,
            stats: ChatStats {
                tokens,
                duration_ms: 0,
                decode_tps,
                truncated: value
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                    == Some("length"),
            },
        })
    }

    async fn stream_with_body(
        &self,
        body: Value,
        purpose: Purpose,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChatStats> {
        let response = self.post_body(&body, true, 0).await?;
        let mut stream = response.bytes_stream();
        let mut buffer = String::new();
        let mut clock = StreamClock::new();
        let mut reported_tps = None;
        let sent_at = std::time::Instant::now();
        let mut first_byte_ms: Option<u128> = None;
        let mut timings: Option<Value> = None;
        let mut truncated = false;
        let mut started_talking = false;

        loop {
            let patience = if started_talking { STREAM_STALL } else { STREAM_FIRST_CHUNK };
            let next = tokio::select! {
                _ = cancel.cancelled() => {
                    return Err(LoaderError::Cancelled);
                }
                next = stream.next() => next,
                _ = tokio::time::sleep(patience) => {
                    return Err(LoaderError::Transport(format!(
                        "llama-server sent nothing for {}s; the engine is not responding",
                        patience.as_secs()
                    )));
                }
            };
            let Some(chunk) = next else {
                break;
            };
            let chunk = chunk.map_err(|error| LoaderError::Transport(error.to_string()))?;
            if !started_talking {
                first_byte_ms = Some(sent_at.elapsed().as_millis());
            }
            started_talking = true;
            buffer.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(newline) = buffer.find('\n') {
                let line = buffer[..newline].trim_end_matches('\r').to_string();
                buffer.drain(..=newline);
                let Some(payload) = line.strip_prefix("data:") else {
                    continue;
                };
                let payload = payload.trim();
                if payload.is_empty() {
                    continue;
                }
                if payload == "[DONE]" {
                    let mut stats = clock.finish();
                    stats.truncated = truncated;
                    if let Some(tps) = reported_tps {
                        stats.decode_tps = Some(tps);
                    }
                    report_timings(purpose, first_byte_ms, timings.as_ref());
                    return Ok(stats);
                }
                let value: Value = match serde_json::from_str(payload) {
                    Ok(value) => value,
                    Err(_) => continue,
                };
                if let Some(found) = value.get("timings") {
                    timings = Some(found.clone());
                }
                if let Some(tps) = value
                    .pointer("/timings/predicted_per_second")
                    .and_then(Value::as_f64)
                {
                    reported_tps = Some(tps);
                }
                if value
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                    == Some("length")
                {
                    truncated = true;
                }
                if let Some(delta) = value.pointer("/choices/0/delta") {
                    if let Some(reasoning) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(Value::as_str)
                    {
                        if !reasoning.is_empty() {
                            sink(StreamChunk::Reasoning(reasoning.to_string()));
                        }
                    }
                    if let Some(content) = delta.get("content").and_then(Value::as_str) {
                        if !content.is_empty() {
                            clock.token();
                            sink(StreamChunk::Token(content.to_string()));
                        }
                    }
                }
            }
        }

        let mut stats = clock.finish();
        stats.truncated = truncated;
        if let Some(tps) = reported_tps {
            stats.decode_tps = Some(tps);
        }
        report_timings(purpose, first_byte_ms, timings.as_ref());
        Ok(stats)
    }
}

/// Translate a non-success response from llama-server into a typed failure.
///
/// Only positively identified backend input-limit errors become
/// `InputContextExceeded`; an allocation failure is `OutOfMemory`; everything
/// else stays a plain model error so it is never mistaken for prompt overflow.
fn server_error(status: reqwest::StatusCode, text: &str) -> LoaderError {
    let lower = text.to_ascii_lowercase();
    let message = format!(
        "llama-server returned {status}: {}",
        jynuu_core::json::clip(text, 800)
    );
    if is_out_of_memory_text(&lower) {
        return LoaderError::OutOfMemory(message);
    }
    if is_context_limit_text(&lower) {
        return LoaderError::InputContextExceeded(message);
    }
    LoaderError::Model(message)
}

fn is_out_of_memory_text(lower: &str) -> bool {
    lower.contains("out of memory")
        || lower.contains("failed to allocate")
        || lower.contains("unable to allocate")
        || lower.contains("allocation failed")
        || lower.contains("bad_alloc")
}

fn is_context_limit_text(lower: &str) -> bool {
    lower.contains("exceed_context_size_error")
        || lower.contains("exceeds the available context size")
        || lower.contains("exceeds available context")
        || lower.contains("exceeds the context size")
        || lower.contains("exceeds the context window")
        || lower.contains("context length exceeded")
        || lower.contains("context size exceeded")
        || lower.contains("prompt is too long")
        || lower.contains("prompt too long")
        || lower.contains("input is too long for the context")
}

/// The smaller context limit a rejection reports, when the body names one.
fn reported_context_limit(text: &str) -> Option<u32> {
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        for pointer in ["/error/n_ctx", "/n_ctx", "/error/context_size", "/context_size"] {
            if let Some(limit) = value.pointer(pointer).and_then(Value::as_u64) {
                if let Ok(limit) = u32::try_from(limit) {
                    if limit > 0 {
                        return Some(limit);
                    }
                }
            }
        }
        if let Some(message) = value.pointer("/error/message").and_then(Value::as_str) {
            if let Some(limit) = parse_limit_from_message(message) {
                return Some(limit);
            }
        }
    }
    parse_limit_from_message(text)
}

fn parse_limit_from_message(message: &str) -> Option<u32> {
    let lower = message.to_ascii_lowercase();
    for marker in [
        "available context size",
        "context size",
        "context length",
        "context window",
        "n_ctx",
    ] {
        let Some(position) = lower.find(marker) else {
            continue;
        };
        let rest = &lower[position + marker.len()..];
        let mut digits = String::new();
        for ch in rest.chars().take(32) {
            if ch.is_ascii_digit() {
                digits.push(ch);
            } else if !digits.is_empty() {
                break;
            }
        }
        if let Ok(limit) = digits.parse::<u32>() {
            if limit > 0 {
                return Some(limit);
            }
        }
    }
    None
}

#[async_trait]
impl InferenceEngine for LlamaServerEngine {
    fn name(&self) -> &'static str {
        "llama-server"
    }

    fn info(&self) -> EngineInfo {
        let mut info = self.info.clone();
        let window = self.reconciled_window();
        info.context = window.per_sequence;
        info.window = window;
        info
    }

    fn window(&self) -> WindowInfo {
        self.reconciled_window()
    }

    fn prepare(&self, request: ChatRequest, stream: bool) -> PreparedRequest {
        let body = self.body(&request, stream);
        let engine_revision = self.info.window.engine_revision;
        PreparedRequest::new(request, stream, body, engine_revision)
    }

    async fn measure(
        &self,
        prepared: &PreparedRequest,
    ) -> std::result::Result<Measurement, CountError> {
        if prepared.engine_revision() != self.info.window.engine_revision {
            return Err(CountError::EngineChanged {
                measured: prepared.engine_revision(),
                current: self.info.window.engine_revision,
            });
        }
        // The bundled llama-server (b12977) counts a chat-completion body with
        // the same parser and template as inference, without decoding a token.
        let response = self
            .client
            .post(format!("{}/v1/chat/completions/input_tokens", self.base_url))
            .timeout(Duration::from_secs(30))
            .json(prepared.body())
            .send()
            .await
            .map_err(|error| CountError::Failed(error.to_string()))?;
        if matches!(response.status().as_u16(), 404 | 405 | 501) {
            return Err(CountError::Unsupported {
                engine_revision: prepared.engine_revision(),
            });
        }
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            return Err(CountError::Failed(format!(
                "llama-server returned {status}: {}",
                jynuu_core::json::clip(&text, 300)
            )));
        }
        let value: Value = response
            .json()
            .await
            .map_err(|error| CountError::Failed(error.to_string()))?;
        let tokens = value
            .get("input_tokens")
            .and_then(Value::as_u64)
            .ok_or_else(|| CountError::Failed("response has no input_tokens".to_string()))?;
        let tokens = usize::try_from(tokens)
            .map_err(|_| CountError::Failed("input_tokens is too large".to_string()))?;
        Ok(Measurement {
            tokens,
            method: CountMethod::Exact,
            engine_revision: prepared.engine_revision(),
        })
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatReply> {
        // A non-streaming call returns nothing until it is done, so the only
        // moment a Stop can be observed is while the request is in flight.
        // Dropping the response future closes the connection, and llama-server
        // stops generating the aborted slot instead of finishing 16k tokens.
        let response = tokio::select! {
            _ = request.cancel.cancelled() => return Err(LoaderError::Cancelled),
            response = self.post(&request, false) => response?,
        };
        let value: Value = tokio::select! {
            _ = request.cancel.cancelled() => return Err(LoaderError::Cancelled),
            value = response.json() => {
                value.map_err(|error| LoaderError::Model(error.to_string()))?
            }
        };
        let message = value
            .pointer("/choices/0/message")
            .cloned()
            .unwrap_or(Value::Null);
        let text = message
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let reasoning = message
            .get("reasoning_content")
            .or_else(|| message.get("reasoning"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let tokens = value
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| text.split_whitespace().count() as u64) as usize;
        let decode_tps = value
            .pointer("/timings/predicted_per_second")
            .and_then(Value::as_f64);
        Ok(ChatReply {
            text,
            reasoning,
            stats: ChatStats {
                tokens,
                duration_ms: 0,
                decode_tps,
                truncated: value
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                    == Some("length"),
            },
        })
    }

    async fn chat_measured(&self, measured: MeasuredRequest) -> Result<ChatReply> {
        let (prepared, _) = measured.into_parts();
        let body = prepared.body().clone();
        let max_tokens = prepared.request().max_tokens;
        let cancel = prepared.request().cancel.clone();
        self.chat_with_body(body, max_tokens, &cancel).await
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChatStats> {
        let response = self.post(&request, true).await?;
        let mut stream = response.bytes_stream();
        let mut buffer = String::new();
        let mut clock = StreamClock::new();
        let mut reported_tps = None;
        // When the request went out, so the wait before the engine says anything
        // can be reported. Prefill is the one part of a call that produces no
        // output at all, which makes it the part a reader experiences as "it
        // did nothing for fifteen seconds" - and the part nobody can see in a
        // log without a line like this.
        let sent_at = std::time::Instant::now();
        let mut first_byte_ms: Option<u128> = None;
        let mut timings: Option<Value> = None;
        // The engine says why it stopped in the final chunk. "length" is the
        // token ceiling, not the model finishing: the text is a fragment.
        let mut truncated = false;
        // Prefill is silent by nature; decoding is not. The first byte is what
        // separates the two, so the allowance changes at it rather than at the
        // first visible token - a model that streams its thinking has been
        // talking for minutes before it emits one.
        let mut started_talking = false;

        loop {
            // A streamed answer is not a request with a deadline; it is a
            // conversation with an engine that is either talking or not. So the
            // bound is silence, not elapsed time: a call that is still emitting
            // tokens is still working however long it takes, and one that has
            // emitted nothing for minutes is finished in every sense but the
            // socket.
            let patience = if started_talking { STREAM_STALL } else { STREAM_FIRST_CHUNK };
            let next = tokio::select! {
                _ = cancel.cancelled() => {
                    return Err(LoaderError::Cancelled);
                }
                next = stream.next() => next,
                _ = tokio::time::sleep(patience) => {
                    return Err(LoaderError::Transport(format!(
                        "llama-server sent nothing for {}s; the engine is not responding",
                        patience.as_secs()
                    )));
                }
            };
            let Some(chunk) = next else {
                break;
            };
            let chunk = chunk.map_err(|error| LoaderError::Transport(error.to_string()))?;
            if !started_talking {
                first_byte_ms = Some(sent_at.elapsed().as_millis());
            }
            started_talking = true;
            buffer.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(newline) = buffer.find('\n') {
                let line = buffer[..newline].trim_end_matches('\r').to_string();
                buffer.drain(..=newline);
                let Some(payload) = line.strip_prefix("data:") else {
                    continue;
                };
                let payload = payload.trim();
                if payload.is_empty() {
                    continue;
                }
                if payload == "[DONE]" {
                    let mut stats = clock.finish();
                    stats.truncated = truncated;
                    if let Some(tps) = reported_tps {
                        stats.decode_tps = Some(tps);
                    }
                    report_timings(request.purpose, first_byte_ms, timings.as_ref());
                    return Ok(stats);
                }
                let value: Value = match serde_json::from_str(payload) {
                    Ok(value) => value,
                    Err(_) => continue,
                };
                if let Some(found) = value.get("timings") {
                    timings = Some(found.clone());
                }
                if let Some(tps) = value
                    .pointer("/timings/predicted_per_second")
                    .and_then(Value::as_f64)
                {
                    reported_tps = Some(tps);
                }
                if value
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                    == Some("length")
                {
                    truncated = true;
                }
                if let Some(delta) = value.pointer("/choices/0/delta") {
                    if let Some(reasoning) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(Value::as_str)
                    {
                        if !reasoning.is_empty() {
                            sink(StreamChunk::Reasoning(reasoning.to_string()));
                        }
                    }
                    if let Some(content) = delta.get("content").and_then(Value::as_str) {
                        if !content.is_empty() {
                            clock.token();
                            sink(StreamChunk::Token(content.to_string()));
                        }
                    }
                }
            }
        }

        let mut stats = clock.finish();
        stats.truncated = truncated;
        if let Some(tps) = reported_tps {
            stats.decode_tps = Some(tps);
        }
        report_timings(request.purpose, first_byte_ms, timings.as_ref());
        Ok(stats)
    }

    async fn chat_stream_measured(
        &self,
        measured: MeasuredRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChatStats> {
        let (prepared, _) = measured.into_parts();
        let body = prepared.body().clone();
        let purpose = prepared.request().purpose;
        self.stream_with_body(body, purpose, sink, cancel).await
    }

    async fn unload(&self) -> Result<()> {
        let child = self
            .child
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(mut child) = child {
            clear_pid(&self.pid_file, child.id());
            let _ = child.kill();
            let _ = child.wait();
        }
        Ok(())
    }
}

impl Drop for LlamaServerEngine {
    fn drop(&mut self) {
        if let Ok(mut child) = self.child.lock() {
            if let Some(mut child) = child.take() {
                clear_pid(&self.pid_file, child.id());
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

fn clear_pid(path: &Path, pid: u32) {
    let recorded = std::fs::read_to_string(path)
        .ok()
        .and_then(|text| text.trim().parse::<u32>().ok());
    if recorded == Some(pid) {
        let _ = std::fs::remove_file(path);
    }
}

/// Kill the engine a previous run left behind.
///
/// Neither Windows nor Unix ends a child with its parent: a crashed shell, a
/// closed console or a force-stop all leave `llama-server` holding the whole
/// model in RAM. The pid file is what makes that recoverable - the engine is
/// only killed when the pid still belongs to a `llama-server` whose parent is
/// gone, so a second copy of the app is not pulled out from under its own
/// window.
///
/// The parent test differs by platform. On Windows a dead parent's pid simply
/// stops resolving. On Unix an orphan is reparented to init (pid 1), which is
/// alive, so a resolving parent is not evidence the owner is still there.
fn reap_orphan(pid_file: &Path) {
    let Ok(text) = std::fs::read_to_string(pid_file) else {
        return;
    };
    let Ok(pid) = text.trim().parse::<u32>() else {
        let _ = std::fs::remove_file(pid_file);
        return;
    };
    let mut system = match sysinfo::System::new() {
        Ok(system) => system,
        Err(_) => return,
    };
    system.refresh_processes(sysinfo::ProcessesToUpdate::All, true);
    let orphan = system.process(sysinfo::Pid::from_u32(pid)).and_then(|process| {
        let name = process.name().to_string_lossy().to_ascii_lowercase();
        let parent = process.parent().map(|p| p.as_u32());
        let ours = parent == Some(std::process::id());
        let parent_gone = if ours {
            false
        } else {
            match parent {
                None => true,
                Some(1) if cfg!(unix) => true,
                Some(parent) => system.process(sysinfo::Pid::from_u32(parent)).is_none(),
            }
        };
        (name.contains("llama-server") && parent_gone).then(|| process.pid())
    });
    if let Some(pid) = orphan {
        tracing::warn!("reaping orphaned llama-server (pid {pid})");
        if let Some(process) = system.process(pid) {
            process.kill();
        }
    }
    let _ = std::fs::remove_file(pid_file);
}

/// Stop the engine this app recorded, without going through the manager.
///
/// The exit path uses this when a load still holds the manager: the window is
/// already gone, and an 8 GiB engine must not outlive it just because the load
/// is still waiting for health. The pid is only acted on when it still names a
/// `llama-server`, so a recycled pid cannot take an unrelated process with it.
/// `reap_orphan` does the same thing on the next launch; this is the same
/// action taken on the way out.
pub fn stop_recorded_engine(data_dir: &Path) {
    let pid_file = data_dir.join(PID_FILE);
    let Ok(text) = std::fs::read_to_string(&pid_file) else {
        return;
    };
    let Ok(pid) = text.trim().parse::<u32>() else {
        let _ = std::fs::remove_file(&pid_file);
        return;
    };
    let mut system = match sysinfo::System::new() {
        Ok(system) => system,
        Err(_) => return,
    };
    system.refresh_processes(sysinfo::ProcessesToUpdate::All, true);
    if let Some(process) = system.process(sysinfo::Pid::from_u32(pid)) {
        let name = process.name().to_string_lossy().to_ascii_lowercase();
        if name.contains("llama-server") {
            tracing::warn!("stopping llama-server (pid {pid}) on exit");
            process.kill();
        }
    }
    let _ = std::fs::remove_file(&pid_file);
}

/// Environment that hides every accelerator from the child process.
///
/// An empty `*_VISIBLE_DEVICES` is the documented way to say "this process sees
/// no device of that kind": CUDA, HIP and ROCm all read it before they
/// enumerate. `--device none` already stops offloading, but a backend that
/// initialises still allocates a context on the card, and a CPU-only run that
/// shows up in `nvidia-smi` is not CPU-only.
const HIDDEN_DEVICE_ENV: &[(&str, &str)] = &[
    ("CUDA_VISIBLE_DEVICES", ""),
    ("HIP_VISIBLE_DEVICES", ""),
    ("ROCR_VISIBLE_DEVICES", ""),
    ("GGML_VK_VISIBLE_DEVICES", ""),
];

/// The request body, as data.
///
/// Kept separate from the engine for the same reason `engine_args` is: the
/// thinking rules are then tests rather than comments, and a build that sends
/// `off` as a `reasoning_effort` fails here instead of inside llama-server,
/// where the template raises on any value outside `('xhigh','medium','low')`.
///
/// `off` travels as `enable_thinking: false`, which is the template's own
/// switch: it emits a closed `<think>` block, so the model answers at once.
///
/// The profile decides which of the two switches is sent at all. A template
/// that never reads `reasoning_effort` is not asked for one - sending a level
/// to a model that cannot distinguish levels is the API promising something the
/// model will ignore - and a template with no `enable_thinking` is not asked to
/// skip a think block it does not have.
fn chat_body(
    request: &ChatRequest,
    stream: bool,
    profile: &jynuu_core::profile::ModelProfile,
) -> Value {
    let messages: Vec<&ChatMessage> = request.messages.iter().collect();
    // What the prefix cache will see, in one line. Two calls share a cached
    // prefix only if their messages are the same string up to the point they
    // diverge, so a warm that missed shows here as two different digests for
    // the same purpose - which is the only way to tell a wrong prompt from an
    // engine that refused to reuse one.
    let mut template_kwargs = serde_json::Map::new();
    // The level is translated into the *model's* vocabulary here, not passed
    // through. The app's ladder is `off/low/medium/xhigh`; Qwen4 validates
    // against `('xhigh','high','low','off')`, so the app's `medium` would be a
    // 500 if sent as-is. `effort_for` maps by position and returns `None`
    // for a model that must not be sent a level at all.
    if let Some(effort) = profile.effort_for(request.reasoning_effort) {
        template_kwargs.insert("reasoning_effort".into(), json!(effort));
    }
    if profile.honours_thinking_switch {
        // Stated rather than left to the template's `undefined` check, so a
        // reader of the body can see which of the two switches decided this
        // call.
        template_kwargs.insert(
            "enable_thinking".into(),
            json!(request.reasoning_effort.thinking_enabled()),
        );
    }

    let mut body = json!({
        "model": "local",
        "messages": messages,
        "stream": stream,
        "temperature": request.sampling.temperature,
        "top_p": request.sampling.top_p,
        "top_k": request.sampling.top_k,
        "min_p": request.sampling.min_p,
        "presence_penalty": request.sampling.presence_penalty,
        "repeat_penalty": request.sampling.repetition_penalty,
        "max_tokens": request.max_tokens,
        "cache_prompt": true,
    });

    // An empty object is not the same request as no kwargs at all: it tells a
    // template that reads `chat_template_kwargs` that the caller had something
    // to say and said nothing.
    if !template_kwargs.is_empty() {
        body["chat_template_kwargs"] = Value::Object(template_kwargs);
    }

    // The per-call ceiling. The engine's own `--reasoning-budget` is what
    // definitely enforces a bound; this asks for a tighter one where the engine
    // honours a per-request value.
    //
    // A zero budget is **not** sent. It used to be, on the reasoning that "do
    // not think" had to reach the engine somehow - but the engine turns a zero
    // budget into `reasoning_effort: 'none'`, and the template validates that
    // field against `('xhigh','medium','low')` and raises. The result was a 500
    // on every call made with thinking off, which is every note and every
    // ranking call, and every call at all once a user picked "off". `off` is
    // `enable_thinking: false` above, which is the template's own switch and
    // emits a closed think block; the budget has nothing left to say.
    if profile.can_think() {
        if let Some(budget) = request.thinking_budget {
            if budget > 0 {
                body["reasoning_budget"] = json!(budget);
            }
        }
    }

    // A schema makes malformed output impossible rather than unlikely, which is
    // what the repair path was built to clean up after.
    if let Some(schema) = &request.json_schema {
        body["json_schema"] = schema.clone();
    }

    // What the prefix cache will see, in one line. Two calls share a cached
    // prefix only when the messages *and* the template kwargs are the same up
    // to the point they diverge: the effort and the thinking switch reach the
    // chat template, so they are part of the rendered prompt even though the
    // message strings are not. Debug, because this is the line to reach for
    // when a warm appears to do nothing.
    tracing::debug!(
        "call {:?}: {} message(s), system {} chars, digest {:016x}, effort {:?}, kwargs {}",
        request.purpose,
        request.messages.len(),
        request.messages.first().map(|message| message.content.len()).unwrap_or(0),
        digest(&request.messages[..request.messages.len().min(1)]),
        request.reasoning_effort,
        body.get("chat_template_kwargs").map(|value| value.to_string()).unwrap_or_else(|| "-".into()),
    );
    body
}

/// How long a blocking call may take.
///
/// Costed from the tokens it was allowed to write at the slowest rate this app
/// supports, plus time for its prompt. A call that spends its whole budget is
/// therefore given the time that budget implies - the deadline can never be
/// tighter than the budget it is bounding.
fn call_timeout(max_tokens: usize) -> Duration {
    let output = Duration::from_secs_f64(max_tokens as f64 / FLOOR_TOKENS_PER_SECOND);
    PROMPT_ALLOWANCE + output
}

/// One line per call saying where its time went.
///
/// A call that produces no output for fifteen seconds looks the same whether
/// the engine is reading a long prompt or has stopped answering, and the two
/// have opposite fixes. The engine reports both numbers itself: `prompt_ms` is
/// the prefill, `predicted_ms` the generation. Logging them costs one line and
/// turns "it does nothing for a while" into a measurement.
fn report_timings(purpose: crate::Purpose, first_byte_ms: Option<u128>, timings: Option<&Value>) {
    let number = |key: &str| {
        timings
            .and_then(|timings| timings.get(key))
            .and_then(Value::as_f64)
    };
    match timings {
        Some(_) => tracing::info!(
            "call {:?}: silent for {} ms, prompt {} tok in {} ms, generated {} tok in {} ms",
            purpose,
            first_byte_ms.unwrap_or(0),
            number("prompt_n").unwrap_or(0.0) as u64,
            number("prompt_ms").unwrap_or(0.0) as u64,
            number("predicted_n").unwrap_or(0.0) as u64,
            number("predicted_ms").unwrap_or(0.0) as u64,
        ),
        None => tracing::info!(
            "call {:?}: silent for {} ms (the engine reported no timings)",
            purpose,
            first_byte_ms.unwrap_or(0)
        ),
    }
}

/// Whether this draft model may speculate for this target, and why not.
///
/// Three things have to hold, and each one has a failure that is worse than
/// being slow:
///
/// * **Same architecture.** A draft proposes token ids the target then accepts
///   or rejects. A different architecture is a different vocabulary, so the
///   ids are not the target's tokens at all - the engine would be guessing in a
///   language the target cannot read. The GGUF header is what decides, not the
///   filename: `gemma4-12b` and the shipped `qwen4exp` are both "a smaller model"
///   and are not interchangeable.
/// * **Smaller than the target.** A draft that is not cheaper to run costs
///   more than it saves; the whole point is that proposing is cheap.
/// * **RAM for both.** The target already took the machine's headroom. Adding a
///   second resident model without checking is how a 16 GiB desktop starts
///   paging, which is the failure `fit_context` exists to prevent.
///
/// Returns the reason as a sentence, so the log says why speculation is off
/// rather than leaving a flag that silently did nothing.
fn draft_refusal(
    target: &Path,
    draft: &Path,
    free_ram_mb: u64,
) -> Option<String> {
    if !draft.is_file() {
        return Some(format!("{} is not a file", draft.display()));
    }
    let target_profile = jynuu_core::profile_for(target);
    let draft_profile = jynuu_core::profile_for(draft);

    if target_profile.arch != draft_profile.arch {
        return Some(format!(
            "{} is {} and {} is {}: a draft must share the target's vocabulary",
            draft.display(),
            draft_profile.arch,
            target.display(),
            target_profile.arch
        ));
    }

    let target_bytes = std::fs::metadata(target).map(|m| m.len()).unwrap_or(0);
    let draft_bytes = std::fs::metadata(draft).map(|m| m.len()).unwrap_or(0);
    if draft_bytes == 0 || draft_bytes >= target_bytes {
        return Some(format!(
            "{} is not smaller than the target, so drafting costs more than it saves",
            draft.display()
        ));
    }

    // The target's own fit already reserved MIN_CONTEXT and RESERVE_MB; what
    // this asks is whether the draft's weights fit in what is left over, with
    // the same reserve the target was given rather than a second one.
    let target_mb = target_bytes / (1024 * 1024);
    let draft_mb = draft_bytes / (1024 * 1024);
    let headroom_mb = free_ram_mb.saturating_sub(target_mb + crate::hardware::RESERVE_MB);
    if draft_mb > headroom_mb {
        return Some(format!(
            "{} needs about {:.1} GiB and only {:.1} GiB is left after the target",
            draft.display(),
            draft_mb as f64 / 1024.0,
            headroom_mb as f64 / 1024.0
        ));
    }
    None
}

/// The one sequence's context after the configured, fitted and trained caps.
fn effective_context(requested: u32, fitted: u32, trained: Option<u32>) -> u32 {
    requested
        .min(fitted)
        .min(trained.unwrap_or(u32::MAX))
}

/// Record the whole path to the effective context, not only its final value.
fn window_info(
    requested: u32,
    fitted: u32,
    trained: Option<u32>,
    revision: u64,
) -> WindowInfo {
    WindowInfo {
        requested,
        fitted,
        trained,
        per_sequence: effective_context(requested, fitted, trained),
        engine_revision: revision,
    }
}

/// The command line, as data.
///
/// Kept separate from `launch` so the CPU-only rule is a test rather than a
/// comment: a build where `-ngl` is dropped, or where a GPU flag survives into
/// a CPU-only run, fails without starting an engine.
///
/// `plan` is `None` for a dense model, which gets exactly the command line it
/// had before this argument existed. `Some` is an MoE model, where the flags it
/// adds are the difference between 13 tok/s and 38.
fn engine_args_with(
    config: &AppConfig,
    model: &Path,
    port: u16,
    layers: i32,
    hardware: &HardwareProfile,
    plan: Option<&crate::planner::ExecutionPlan>,
    trained: Option<u32>,
) -> Vec<OsString> {
    // The configured context is what the user asked for; the profile is what
    // the machine can hold; the header is what the model was trained for. The
    // smallest is the only one that is all three. A context past the trained
    // window does not fail - it extrapolates the position encoding and answers
    // with confidence and nonsense, which is the one failure a user cannot see.
    let asked = config.context.min(hardware.context);
    let context = effective_context(config.context, hardware.context, trained);
    if let Some(trained) = trained {
        if trained < asked {
            tracing::warn!(
                "the model was trained for {trained} tokens; -c is {context} rather than {asked}"
            );
        }
    }
    let mut args: Vec<OsString> = vec![
        "-m".into(),
        jynuu_core::config::plain_path(model).into_os_string(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string().into(),
        "-c".into(),
        context.to_string().into(),
        "-fa".into(),
        "on".into(),
        "-np".into(),
        "1".into(),
        "--jinja".into(),
        "--no-webui".into(),
        // The engine's default is -1: unrestricted. That is how a single turn
        // became an hour of "Planning..." - the model was never told to stop,
        // so it kept deliberating until the request budget ran out and the
        // answer was lost with the thought. The ceiling bounds every call, and
        // the message is what turns a cut-off thought into an answer instead of
        // nothing.
        "--reasoning-budget".into(),
        THINK_BUDGET_CEILING.to_string().into(),
        "--reasoning-budget-message".into(),
        THINK_BUDGET_MESSAGE.into(),
        // Every turn resends the conversation, and each one differs from the
        // last by a single message at the end. Without this the engine
        // re-prefills the whole prompt for a prefix it already holds; with it,
        // the shared head is reused and only the new tail is read. 256 is the
        // documented minimum chunk worth shifting for.
        "--cache-reuse".into(),
        "256".into(),
        // Five idle minutes and the engine gives its cache back. On a 16 GiB
        // machine the 32k KV cache is ~1.5 GiB held for a conversation the user
        // walked away from, and the next turn pays a reload that is memory
        // mapped, so it costs seconds rather than the afternoon the cache was
        // going to cost every other window.
        "--sleep-idle-seconds".into(),
        "300".into(),
    ];

    if config.cpu_only {
        // Four flags, because no single one covers the whole surface:
        //   -ngl 0             no model layer in VRAM
        //   --device none      no device is a candidate for offloading at all
        //   --no-kv-offload    the KV cache stays in RAM
        //   --no-op-offload    host tensor operations are not pushed to a device
        // `-ngl` is passed even though it is 0: this build defaults it to
        // `auto`, so leaving it off would let llama.cpp offload on its own.
        args.extend(["-ngl".into(), "0".into()]);
        args.extend(["--device".into(), "none".into()]);
        args.push("--no-kv-offload".into());
        args.push("--no-op-offload".into());
    } else if layers > 0 {
        args.extend(["-ngl".into(), layers.to_string().into()]);
    }

    // The count comes from the machine rather than from llama.cpp's own guess,
    // which counts logical processors on some builds and half of them on
    // others. A count the user typed wins outright: it is the one setting that
    // exists to override this. Zero means the machine could not be measured, in
    // which case saying nothing is better than saying one.
    let threads = config.threads.unwrap_or(hardware.threads as u32);
    if threads > 0 {
        // Both, or the prefill runs on the engine's own guess while generation
        // uses the count that was asked for.
        args.extend(["-t".into(), threads.to_string().into()]);
        args.extend(["-tb".into(), threads.to_string().into()]);
    }

    // Speculative decoding: the only lever there is on tokens per second, and
    // the one that costs a second model resident in RAM. A refusal is logged and
    // the run continues without it - a draft that cannot serve this target is
    // not a reason to refuse the turn.
    //
    // `--spec-type` may be given once. A draft model the user configured wins
    // over the plan's MTP head: both would be the same flag, and the one written
    // last would silently replace the other.
    let mut drafting_with_model = false;
    if let Some(draft) = &config.draft_model {
        let draft = jynuu_core::config::plain_path(draft);
        match draft_refusal(model, &draft, hardware.free_ram_mb) {
            None => {
                tracing::info!("speculative decoding: drafting with {}", draft.display());
                args.extend(["--spec-draft-model".into(), draft.into_os_string()]);
                // Stated rather than left to the engine's default, so the log and
                // the command line agree about what mode the engine is in.
                args.extend(["--spec-type".into(), "draft-simple".into()]);
                drafting_with_model = true;
            }
            Some(reason) => {
                tracing::warn!("speculative decoding off: {reason}");
            }
        }
    }

    // The MoE plan, when there is one. Every flag here was measured against the
    // real 35B on this class of machine, and each is worth a line because each
    // was tried without it:
    //
    //   --n-cpu-moe N      all N layers' experts on the host. The single
    //                      biggest lever: 13.02 → 31.14 tok/s. All or nothing -
    //                      a partial split measured 8.0 tok/s.
    //   --moe-cache-mib    VRAM for demoted experts. 31.14 → 32.81.
    //   --spec-type        the model's own MTP head as the draft. 32.81 → 38.27,
    //                      accepting 73% of drafts. Only ever set when the file
    //                      carries the head, and only when the model is split:
    //                      on a pure CPU run it measured *slower*.
    //   --load-mode mmap   with --lazy-mode on, the n-gram table is paged from
    //                      disk instead of held resident. It is a third of this
    //                      model in one tensor.
    if let Some(plan) = plan {
        if plan.cpu_moe_layers > 0 {
            args.extend([
                "--n-cpu-moe".into(),
                plan.cpu_moe_layers.to_string().into(),
            ]);
        }
        if plan.moe_cache_mib > 0 {
            args.extend([
                "--moe-cache-mib".into(),
                plan.moe_cache_mib.to_string().into(),
            ]);
        }
        if plan.draft_mtp && !drafting_with_model {
            args.extend(["--spec-type".into(), "draft-mtp".into()]);
            // Two, the measured depth: the head drafts a short run and the
            // target verifies it, so a deeper draft is wasted work on a miss.
            args.extend(["--spec-draft-n-max".into(), "2".into()]);
        }
        if plan.stream_from_disk {
            args.extend(["--load-mode".into(), "mmap".into()]);
            args.extend(["--lazy-mode".into(), "on".into()]);
        }
    }

    args
}

/// The execution plan a launch gets, or the refusal to show the user.
///
/// A CPU-only build is a machine with no usable card by definition, so the
/// planner still has to run for an MoE: fitting the dense part and paging the
/// experts is what lets the 35B run in 17 GiB of RAM. Skipping it in a
/// CPU-only build fell through to the dense gate, which sizes the model by its
/// 33 GiB file and refused every load on a 21 GiB machine.
///
/// `Ok(None)` means the planner has no opinion (a dense model) and the
/// caller's own gate decides.
fn plan_launch(
    inventory: Option<&jynuu_core::tensors::TensorInventory>,
    cpu_only: bool,
    free_vram_mib: Option<u64>,
    free_ram_mb: u64,
    requested_context: u32,
    kv_mb: impl Fn(u32) -> u64,
) -> std::result::Result<Option<crate::planner::ExecutionPlan>, crate::planner::NoPlan> {
    let Some(inventory) = inventory.filter(|inventory| inventory.is_moe()) else {
        return Ok(None);
    };
    // A CPU-only build never hands a layer to a card, whatever the machine
    // reports: the plan is the no-card plan.
    let free_vram_mib = if cpu_only { None } else { free_vram_mib };
    crate::planner::plan(
        inventory,
        free_ram_mb,
        free_vram_mib,
        requested_context,
        kv_mb,
        crate::hardware::MIN_CONTEXT,
    )
    .map(Some)
}

/// `JYNUU_GPU_LAYERS=99`, the default, means "all of them, if they fit". They
/// do not fit on an 8 GB card holding a 35 GB model plus a 32k context:
/// llama.cpp then pages the overflow over PCIe on every token, which measured
/// 1.0 tok/s against 8.9 tok/s with the model on the CPU.
/// Offloading pays only when the weights and the context fit in the VRAM that
/// is actually free.
fn offload_layers(config: &AppConfig, model: &Path) -> i32 {
    // A CPU-only run does not read the card, so it does not ask about it
    // either: `nvidia-smi` on a machine that has one is a wasted process, and
    // on a machine that does not it is a warning in the log.
    if config.cpu_only || config.gpu_layers <= 0 {
        return 0;
    }
    if config.gpu_layers != 99 {
        return config.gpu_layers;
    }
    let (Some(vram), Ok(_)) = (jynuu_core::gpu::nvidia_vram(), std::fs::metadata(model)) else {
        return 0;
    };
    // All shards: a split model whose first shard fits in VRAM and whose
    // second does not is a model that spills, and the whole point of this
    // decision is not to spill.
    let weights_gb = jynuu_core::model_bytes(model) as f64 / 1024.0 / 1024.0 / 1024.0;
    let free_gb = (vram.total_gb - vram.used_gb).max(0.0);
    // The KV cache and compute buffers for this model at 32k come to roughly
    // 1.5 GiB; anything less headroom and the driver starts spilling again.
    if weights_gb + 1.5 <= free_gb {
        tracing::info!(
            "offloading all layers: {weights_gb:.1} GiB of weights fit in {free_gb:.1} GiB of free VRAM"
        );
        99
    } else {
        tracing::info!(
            "keeping the model on the CPU: {weights_gb:.1} GiB of weights plus a 32k \
             context do not fit in {free_gb:.1} GiB of free VRAM"
        );
        0
    }
}

async fn wait_until_healthy(base_url: &str, child: &mut Child, log_path: &Path) -> Result<()> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(|error| LoaderError::Model(error.to_string()))?;
    let deadline = tokio::time::Instant::now() + HEALTH_TIMEOUT;
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(LoaderError::Model(format!(
                "llama-server exited during load ({status}). Log tail:\n{}",
                log_tail(log_path)
            )));
        }
        match client.get(format!("{base_url}/health")).send().await {
            Ok(response) if response.status().is_success() => return Ok(()),
            _ => {}
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(LoaderError::Model(format!(
                "llama-server did not become healthy within {}s. Log tail:\n{}",
                HEALTH_TIMEOUT.as_secs(),
                log_tail(log_path)
            )));
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

fn log_tail(path: &Path) -> String {
    let Ok(mut file) = std::fs::File::open(path) else {
        return "(no log)".to_string();
    };
    let length = file.metadata().map(|m| m.len()).unwrap_or(0);
    let start = length.saturating_sub(4000);
    if file.seek(SeekFrom::Start(start)).is_err() {
        return "(log unreadable)".to_string();
    }
    let mut text = String::new();
    let _ = file.read_to_string(&mut text);
    text
}

fn free_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

/// Where `llama-server` is looked for, in order: the configured path, a `bin`
/// folder beside the executable and in the working directory, then PATH.
/// Runtime folders a packaged build may carry beside the executable.
///
/// The CPU and CUDA builds each look only at their own bundled runtime.
/// The universal `Gpu` build picks by the vendor it finds and keeps Vulkan as
/// the general GPU fallback; AMD asks Vulkan first because it works across the
/// whole Radeon range, with a ROCm/HIP folder as the second choice. The plain
/// `bin/` folder stays the checkout layout and is checked after these.
pub fn runtime_dirs(cpu_only: bool, vendor: jynuu_core::gpu::GpuVendor) -> &'static [&'static str] {
    use jynuu_core::config::BuildVariant;
    use jynuu_core::gpu::GpuVendor;
    match jynuu_core::config::BUILD_VARIANT {
        BuildVariant::Cpu => &["bin-cpu"],
        BuildVariant::Cuda => &["bin-cuda"],
        BuildVariant::Gpu => {
            if cpu_only {
                return &["bin-cpu"];
            }
            match vendor {
                GpuVendor::Nvidia => &["bin-cuda", "bin-vulkan"],
                GpuVendor::Amd => &["bin-rocm", "bin-vulkan"],
                GpuVendor::Other | GpuVendor::None => &["bin-vulkan"],
            }
        }
    }
}

pub fn find_llama_server(config: &AppConfig) -> Option<PathBuf> {
    if let Some(path) = &config.llama_server {
        if path.is_file() {
            return Some(path.clone());
        }
        // A bare command name is resolved by the OS.
        if path.components().count() == 1 {
            return Some(path.clone());
        }
    }
    let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    let runtimes = runtime_dirs(config.cpu_only, jynuu_core::gpu::vendor());
    let mut roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            for dir in runtimes {
                roots.push(parent.join(dir));
            }
            roots.push(parent.join("bin"));
            roots.push(parent.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for dir in runtimes {
            roots.push(cwd.join(dir));
        }
        roots.push(cwd.join("bin"));
        roots.push(cwd);
    }
    for root in roots {
        let candidate = root.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Write a small marker into the log before launch. Useful when a stale log
/// makes a new failure look like the previous one.
pub fn note_launch(log_path: &Path, model: &Path) {
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(file, "\n--- launching llama-server with {} ---", model.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Purpose;
    use jynuu_core::config::{ReasoningEffort, Sampling};

    fn config(cpu_only: bool, threads: Option<u32>, gpu_layers: i32) -> AppConfig {
        let mut config = AppConfig::from_env();
        config.cpu_only = cpu_only;
        config.threads = threads;
        config.gpu_layers = gpu_layers;
        config.context = 4096;
        config
    }

    /// A profile that constrains nothing, so the arguments under test are the
    /// configured ones. Tests that care about the fit pass their own.
    fn roomy(context: u32) -> HardwareProfile {
        HardwareProfile {
            total_ram_mb: 32_768,
            free_ram_mb: 20_480,
            physical_cores: 10,
            threads: 8,
            context,
        }
    }

    /// llama.cpp cannot open a Windows verbatim path: it rewrites the
    /// separators to `/` and then fails on `\\?\C:/...`. A model chosen from
    /// another drive arrives as a verbatim path from `canonicalize`, and the
    /// command line must hand the engine the readable form instead.
    #[test]
    fn a_verbatim_model_path_is_not_passed_to_the_engine() {
        let config = config(true, None, 0);
        let hardware = roomy(config.context);
        let line: Vec<String> = engine_args_with(
            &config,
            Path::new(r"\\?\C:\models\m.gguf"),
            9000,
            0,
            &hardware,
            None,
            None,
        )
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
        let model = value(&line, "-m");
        if cfg!(windows) {
            assert_eq!(model, r"C:\models\m.gguf");
            assert!(!model.starts_with(r"\\?\"));
        } else {
            assert_eq!(model, r"\\?\C:\models\m.gguf");
        }
    }

    fn args(config: &AppConfig) -> Vec<String> {
        line(config, &roomy(config.context))
    }

    fn line(config: &AppConfig, hardware: &HardwareProfile) -> Vec<String> {
        planned_line(config, hardware, None, None)
    }

    /// The command line for a run with this plan, as strings a test can read.
    fn planned_line(
        config: &AppConfig,
        hardware: &HardwareProfile,
        plan: Option<&crate::planner::ExecutionPlan>,
        trained: Option<u32>,
    ) -> Vec<String> {
        engine_args_with(
            config,
            Path::new("m.gguf"),
            9000,
            plan.map_or_else(|| offload_layers(config, Path::new("m.gguf")), |plan| plan.gpu_layers),
            hardware,
            plan,
            trained,
        )
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect()
    }

    fn value<'a>(line: &'a [String], flag: &str) -> &'a str {
        let at = line
            .iter()
            .position(|arg| arg == flag)
            .unwrap_or_else(|| panic!("{flag} is missing"));
        &line[at + 1]
    }

    /// The point of the mode: nothing in the command line may hand work to a
    /// device. `-ngl 0` alone is not enough, because the flag's default is
    /// `auto` - omitting it would let llama.cpp offload on its own.
    #[test]
    fn a_cpu_only_run_passes_no_gpu_surface_at_all() {
        let line = args(&config(true, None, 99));
        for flag in ["-ngl", "--device", "--no-kv-offload", "--no-op-offload"] {
            assert!(line.iter().any(|arg| arg == flag), "{flag} is missing");
        }
        let value = |flag: &str| {
            let at = line.iter().position(|arg| arg == flag).unwrap();
            line[at + 1].clone()
        };
        assert_eq!(value("-ngl"), "0", "no layer may go to VRAM");
        assert_eq!(value("--device"), "none", "no device may be a candidate");
        assert!(
            !line.iter().any(|arg| arg == "-nkvo" || arg == "--kv-offload"),
            "KV offloading must be off, not merely unspecified"
        );
    }

    /// A CPU-only run with `JYNUU_GPU_LAYERS=99` set must still be CPU-only:
    /// the mode wins over the layer count, or the two settings disagree and
    /// the one the user typed last happens to decide.
    #[test]
    fn cpu_only_overrides_a_layer_count_and_never_probes_the_card() {
        let config = config(true, None, 99);
        assert_eq!(offload_layers(&config, Path::new("m.gguf")), 0);
        assert!(args(&config).windows(2).all(|pair| pair != ["-ngl", "99"]));
    }

    /// A CPU-only build still has to plan an MoE: the dense gate sizes the
    /// model by its 33 GiB file and refused the 35B on a 21 GiB machine,
    /// while the planner runs it with the dense part resident and the experts
    /// paged. A card the machine happens to have is ignored in this mode.
    #[test]
    fn a_cpu_only_build_plans_the_moe_instead_of_refusing_it_by_file_size() {
        const MIB: u64 = 1024 * 1024;
        let per_layer = 19_744 * MIB / 41;
        let inventory = jynuu_core::tensors::TensorInventory {
            expert: jynuu_core::tensors::ClassBytes { bytes: 19_744 * MIB, tensors: 123 },
            attention: jynuu_core::tensors::ClassBytes { bytes: 1_241 * MIB, tensors: 263 },
            embedding_table: jynuu_core::tensors::ClassBytes { bytes: 10_987 * MIB, tensors: 1 },
            mtp: jynuu_core::tensors::ClassBytes { bytes: 8 * MIB, tensors: 26 },
            other: jynuu_core::tensors::ClassBytes { bytes: 1_503 * MIB, tensors: 498 },
            total_bytes: 33_483 * MIB,
            tensor_count: 911,
            blocks_seen: (0..=40).collect(),
            expert_bytes_by_block: (0..41).map(|block| (block, per_layer)).collect(),
            mtp_block: Some(40),
            ..Default::default()
        };
        let kv = |_| 192;
        let plan = plan_launch(Some(&inventory), true, Some(8 * 1024), 21 * 1024, 8_192, kv)
            .expect("a CPU-only build must not skip the planner for an MoE")
            .expect("an MoE gets a plan");
        assert_eq!(plan.gpu_layers, 0, "a CPU-only build never offloads");
        assert!(plan.stream_from_disk, "the experts and table are paged, not held");
        assert!(!plan.draft_mtp, "MTP measured slower on a pure CPU run");

        // The same inventory on a dense model is the planner's non-business.
        let dense = jynuu_core::tensors::TensorInventory {
            expert: jynuu_core::tensors::ClassBytes::default(),
            ..inventory
        };
        assert!(plan_launch(Some(&dense), true, None, 21 * 1024, 8_192, kv)
            .expect("a dense model is not refused here")
            .is_none());
    }

    /// The ordinary path is unchanged: a layer count is passed only when it is
    /// above zero, and nothing else is added.
    #[test]
    fn an_ordinary_run_is_untouched() {
        let line = args(&config(false, None, 12));
        let at = line.iter().position(|arg| arg == "-ngl").expect("-ngl is passed");
        assert_eq!(line[at + 1], "12");
        assert!(!line.iter().any(|arg| arg == "--device"));
        assert!(!line.iter().any(|arg| arg == "--no-kv-offload"));

        // Zero layers without the mode: the flag stays off, as it always did.
        let none = args(&config(false, None, 0));
        assert!(!none.iter().any(|arg| arg == "-ngl"));
    }

    /// A thread count has to reach both generation and prefill, or the prompt
    /// is read on the engine's own guess.
    #[test]
    fn a_thread_count_reaches_generation_and_batch() {
        let line = args(&config(true, Some(6), 99));
        assert_eq!(value(&line, "-t"), "6");
        assert_eq!(value(&line, "-tb"), "6");
    }

    /// With nothing configured the count comes from the machine rather than
    /// from llama.cpp's own guess - and a count the user typed still wins.
    #[test]
    fn the_thread_count_comes_from_the_machine_unless_one_was_typed() {
        let derived = line(&config(true, None, 99), &roomy(4096));
        assert_eq!(value(&derived, "-t"), "8", "the profile's capped count");

        let typed = line(&config(true, Some(12), 99), &roomy(4096));
        assert_eq!(value(&typed, "-t"), "12", "an explicit count is not capped");

        // Nothing measured: saying nothing is better than saying one, because
        // an engine told to use one thread cannot use the other fifteen.
        let unmeasured = line(
            &config(true, None, 99),
            &HardwareProfile {
                threads: 0,
                ..roomy(4096)
            },
        );
        assert!(!unmeasured.iter().any(|arg| arg == "-t"));
    }

    /// The context is the smaller of what the user asked for and what the RAM
    /// allows. The second half is what keeps a 16 GiB machine out of the page
    /// file; the first half is why the fit may never raise the setting.
    #[test]
    fn the_context_is_the_smaller_of_the_setting_and_the_ram() {
        let tight = line(&config(true, None, 0), &roomy(2048));
        assert_eq!(value(&tight, "-c"), "2048", "the machine's limit wins");

        let roomy_line = line(&config(true, None, 0), &roomy(65_536));
        assert_eq!(value(&roomy_line, "-c"), "4096", "the setting wins");
    }

    /// A context past the trained window does not fail - it extrapolates the
    /// position encoding and answers with confidence and nonsense, which is the
    /// one failure a user cannot see. The header is the third cap.
    #[test]
    fn the_context_never_exceeds_what_the_model_was_trained_for() {
        let mut config = config(false, None, 0);
        config.context = 200_000;
        let line = planned_line(&config, &roomy(262_144), None, Some(32_768));
        assert_eq!(
            value(&line, "-c"),
            "32768",
            "the model was trained for 32k, so 200k is extrapolation"
        );
    }

    /// With no header to read, the cap is the old one: setting against RAM.
    #[test]
    fn a_model_without_a_trained_context_keeps_the_configured_one() {
        let mut config = config(false, None, 0);
        config.context = 65_536;
        let line = planned_line(&config, &roomy(262_144), None, None);
        assert_eq!(value(&line, "-c"), "65536");
    }

    /// The window records each of the three caps and the single sequence's
    /// final `-c`, and the launched command line uses that same value.
    #[test]
    fn the_window_matches_the_single_sequence_context() {
        let mut config = config(false, None, 0);
        config.context = 65_536;
        let window = window_info(config.context, 32_768, Some(16_384), 7);
        assert_eq!(window.requested, 65_536);
        assert_eq!(window.fitted, 32_768);
        assert_eq!(window.trained, Some(16_384));
        assert_eq!(window.per_sequence, 16_384);
        assert_eq!(window.engine_revision, 7);

        let line = planned_line(&config, &roomy(32_768), None, Some(16_384));
        assert_eq!(value(&line, "-c"), window.per_sequence.to_string());
        assert_eq!(value(&line, "-np"), "1");
    }

    /// Every turn resends the conversation and differs from the last by one
    /// message. Without reuse the whole prefix is prefill on every turn.
    #[test]
    fn a_shared_prefix_is_reused_instead_of_refilled() {
        let line = args(&config(true, None, 0));
        let chunk: u64 = value(&line, "--cache-reuse").parse().expect("a number");
        assert!(chunk > 0, "zero is the engine's default, which is off");
    }

    /// A conversation nobody is having must not hold 1.5 GiB of KV cache.
    #[test]
    fn an_idle_engine_gives_its_cache_back() {
        let line = args(&config(true, None, 0));
        let seconds: u64 = value(&line, "--sleep-idle-seconds")
            .parse()
            .expect("a number");
        assert!(
            seconds > 0 && seconds <= 900,
            "{seconds}s is not an idle timeout a user would notice"
        );
    }

    /// No draft configured is the default and the ordinary run: nothing about
    /// speculation may reach the command line, or every launch pays for a mode
    /// nobody asked for.
    #[test]
    fn no_draft_means_no_speculation_on_the_command_line() {
        let mut config = config(true, None, 0);
        config.draft_model = None;
        let line = args(&config);
        assert!(!line.iter().any(|arg| arg == "--spec-draft-model"));
        assert!(!line.iter().any(|arg| arg == "--spec-type"));
    }

    /// The rule that makes this safe: a draft of another architecture proposes
    /// token ids the target's vocabulary does not contain, so it cannot serve
    /// it. The two files in `models/` are exactly this case - a 12B gemma and
    /// the shipped qwen4exp - and the guard has to refuse rather than start an
    /// engine that would guess in the wrong language.
    #[test]
    fn a_draft_of_another_architecture_is_refused() {
        let target = Path::new("models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        let draft = Path::new("models/gemma4-12b-q4_k_m.gguf");
        if !target.is_file() || !draft.is_file() {
            return; // the weights are not on this machine; nothing to check
        }
        let reason = draft_refusal(target, draft, 64 * 1024)
            .expect("a gemma draft cannot serve a qwen4exp target");
        assert!(
            reason.contains("vocabulary"),
            "the reason must say why, not just no: {reason}"
        );
    }

    /// A draft that is not smaller costs more to run than it saves, whatever
    /// its architecture. Refused on size alone.
    #[test]
    fn a_draft_that_is_not_smaller_is_refused() {
        let dir = std::env::temp_dir().join("jynuu-draft-size");
        let _ = std::fs::create_dir_all(&dir);
        let target = dir.join("target.gguf");
        let draft = dir.join("draft.gguf");
        std::fs::write(&target, vec![0u8; 4096]).expect("write target");
        std::fs::write(&draft, vec![0u8; 8192]).expect("write draft");

        let reason = draft_refusal(&target, &draft, 64 * 1024).expect("a larger draft is refused");
        assert!(reason.contains("not smaller"), "{reason}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A second model resident in RAM is the cost of this feature, so a machine
    /// that cannot hold both is refused rather than paged.
    #[test]
    fn a_draft_that_does_not_fit_in_what_is_left_is_refused() {
        let dir = std::env::temp_dir().join("jynuu-draft-ram");
        let _ = std::fs::create_dir_all(&dir);
        let target = dir.join("target.gguf");
        let draft = dir.join("draft.gguf");
        // 64 MiB and 32 MiB of zeros: same "architecture" (both unreadable, so
        // both default), draft smaller, so only the RAM check can refuse.
        std::fs::write(&target, vec![0u8; 64 * 1024 * 1024]).expect("write target");
        std::fs::write(&draft, vec![0u8; 32 * 1024 * 1024]).expect("write draft");

        let reason = draft_refusal(&target, &draft, 64)
            .expect("no room for a second model means no speculation");
        assert!(reason.contains("left after the target"), "{reason}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A missing file is refused with its path, not by starting an engine that
    /// would fail to load it.
    #[test]
    fn a_missing_draft_is_refused() {
        let reason = draft_refusal(
            Path::new("models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
            Path::new("models/not-here.gguf"),
            64 * 1024,
        )
        .expect("a missing draft is refused");
        assert!(reason.contains("not a file"), "{reason}");
    }

    /// The child must not see a card even if a backend would initialise one
    /// before `--device none` is read.
    #[test]
    fn the_child_is_told_the_machine_has_no_accelerator() {
        for (key, value) in HIDDEN_DEVICE_ENV {
            assert!(
                key.ends_with("_VISIBLE_DEVICES"),
                "{key} is not a device-hiding variable"
            );
            assert_eq!(*value, "", "{key} must hide every device, not select one");
        }
        assert!(
            HIDDEN_DEVICE_ENV.iter().any(|(key, _)| *key == "CUDA_VISIBLE_DEVICES"),
            "the CUDA backend is the one this app's runtime ships"
        );
    }

    #[test]
    fn an_exit_does_not_kill_a_process_the_pid_file_does_not_name() {
        let dir = std::env::temp_dir().join(format!("jynuu-exit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pid_file = dir.join(PID_FILE);
        // This test's own pid: not a llama-server, so the name guard must leave
        // it alone. Reaching the assertion is the proof it did.
        std::fs::write(&pid_file, std::process::id().to_string()).unwrap();
        stop_recorded_engine(&dir);
        assert!(!pid_file.exists(), "the stale pid file is still cleared");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The killing branch, without an engine or a model: a stock shell copied
    /// to a file named `llama-server-stub.exe` is a process whose name passes
    /// the guard, and the test can watch it die.
    #[cfg(windows)]
    #[test]
    fn a_recorded_llama_server_is_stopped() {
        let dir = std::env::temp_dir().join(format!("jynuu-kill-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("llama-server-stub.exe");
        let shell = std::env::var_os("COMSPEC")
            .unwrap_or_else(|| "C:\\Windows\\System32\\cmd.exe".into());
        std::fs::copy(&shell, &exe).expect("a copy of the shell stands in for the engine");
        let mut child = std::process::Command::new(&exe)
            .args(["/c", "ping", "-n", "600", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("the stand-in engine starts");

        let pid_file = dir.join(PID_FILE);
        std::fs::write(&pid_file, child.id().to_string()).unwrap();
        stop_recorded_engine(&dir);

        let mut exited = false;
        for _ in 0..50 {
            if child.try_wait().expect("the child is still ours").is_some() {
                exited = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let _ = child.kill();
        assert!(exited, "the recorded llama-server is killed");
        assert!(!pid_file.exists(), "the pid file is cleared");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The same killing branch on Unix, where the exit hook and orphan reaper
    /// matter just as much: a copy of `sleep` named `llama-server-stub` passes
    /// the name guard, and the test watches it die.
    #[cfg(unix)]
    #[test]
    fn a_recorded_llama_server_is_stopped() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("jynuu-kill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("llama-server-stub");
        let sleep = ["/bin/sleep", "/usr/bin/sleep"]
            .into_iter()
            .map(std::path::Path::new)
            .find(|path| path.is_file())
            .expect("a sleep binary stands in for the engine");
        std::fs::copy(sleep, &exe).expect("a copy of sleep stands in for the engine");
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut child = std::process::Command::new(&exe)
            .arg("600")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("the stand-in engine starts");

        let pid_file = dir.join(PID_FILE);
        std::fs::write(&pid_file, child.id().to_string()).unwrap();
        stop_recorded_engine(&dir);

        let mut exited = false;
        for _ in 0..50 {
            if child.try_wait().expect("the child is still ours").is_some() {
                exited = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let _ = child.kill();
        assert!(exited, "the recorded llama-server is killed");
        assert!(!pid_file.exists(), "the pid file is cleared");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- the thinking level --------------------------------------------------

    fn request_with(effort: ReasoningEffort) -> ChatRequest {
        ChatRequest::new(Purpose::Answer, vec![ChatMessage::user("hi")]).with_effort(effort)
    }

    /// The shipped model's profile: its template reads both switches and
    /// validates against its own effort values.
    ///
    /// `accepted_efforts` is what `effort_for` maps through, so a "capable"
    /// profile without them is a profile that reads an effort switch and can be
    /// told nothing - which is why this helper carries them.
    fn capable() -> jynuu_core::profile::ModelProfile {
        jynuu_core::profile::ModelProfile {
            label: "Qwen4 35B A3B".into(),
            honours_effort: true,
            honours_thinking_switch: true,
            accepted_efforts: vec!["low".into(), "medium".into(), "xhigh".into()],
            ..Default::default()
        }
    }

    /// The template raises on a `reasoning_effort` outside its three values, so
    /// `off` must never be sent as one. It is `enable_thinking: false` instead.
    #[test]
    fn thinking_off_travels_as_enable_thinking_not_as_an_effort() {
        let body = chat_body(&request_with(ReasoningEffort::Off), false, &capable());
        let kwargs = &body["chat_template_kwargs"];
        assert_eq!(kwargs["enable_thinking"], json!(false));
        assert!(
            kwargs.get("reasoning_effort").is_none(),
            "off is not one of the template's three efforts and would raise"
        );
    }

    /// Every other level is one the template accepts, and leaves thinking on.
    #[test]
    fn the_other_levels_reach_the_template_and_keep_thinking_on() {
        for effort in [ReasoningEffort::Low, ReasoningEffort::Medium, ReasoningEffort::Xhigh] {
            let body = chat_body(&request_with(effort), false, &capable());
            let kwargs = &body["chat_template_kwargs"];
            assert_eq!(kwargs["reasoning_effort"], json!(effort.as_str()));
            assert_eq!(kwargs["enable_thinking"], json!(true));
        }
    }

    /// The level is a thinking control, not a sampling one: the model card's
    /// values still go out whatever was chosen.
    #[test]
    fn choosing_an_effort_does_not_disturb_the_sampling() {
        let card = Sampling::answer();
        for effort in ReasoningEffort::all() {
            let body = chat_body(&request_with(effort), false, &capable());
            assert_eq!(body["temperature"], json!(card.temperature));
            assert_eq!(body["top_p"], json!(card.top_p));
            assert_eq!(body["top_k"], json!(card.top_k));
            assert_eq!(body["repeat_penalty"], json!(card.repetition_penalty));
        }
    }

    /// A per-call ceiling has to reach the engine, or the only bound is the
    /// engine-wide one and a plan could deliberate for far longer than its
    /// class allows. Zero is the exception and has its own test: it is not a
    /// budget, it is `off`, and the engine renders it as a value the template
    /// raises on.
    #[test]
    fn a_thinking_budget_reaches_the_body() {
        let request = ChatRequest::new(Purpose::Plan, vec![ChatMessage::user("hi")])
            .with_effort(ReasoningEffort::Medium)
            .with_thinking_budget(jynuu_core::config::THINK_BUDGET_MEDIUM);
        let body = chat_body(&request, false, &capable());
        assert_eq!(
            body["reasoning_budget"],
            json!(jynuu_core::config::THINK_BUDGET_MEDIUM)
        );
    }

    /// A call that asked for no budget says nothing about one, rather than
    /// sending a null the engine would have to interpret.
    #[test]
    fn a_call_without_a_budget_sends_none() {
        let body = chat_body(&request_with(ReasoningEffort::Medium), false, &capable());
        assert!(body.get("reasoning_budget").is_none());
    }

    /// A schema is what makes malformed JSON impossible rather than merely
    /// unlikely - which is the only reason the repair path exists.
    #[test]
    fn a_schema_reaches_the_body() {
        let schema = json!({"type": "object"});
        let request = ChatRequest::new(Purpose::Plan, vec![ChatMessage::user("hi")])
            .with_json_schema(schema.clone());
        let body = chat_body(&request, false, &capable());
        assert_eq!(body["json_schema"], schema);
    }

    /// A model whose template never reads `reasoning_effort` must not be sent
    /// one. The engine would accept it and the template would ignore it, which
    /// is a setting the user can move with nothing behind it.
    #[test]
    fn a_model_without_an_effort_switch_is_not_sent_an_effort() {
        let profile = jynuu_core::profile::ModelProfile {
            honours_effort: false,
            honours_thinking_switch: true,
            ..capable()
        };
        let body = chat_body(&request_with(ReasoningEffort::Xhigh), false, &profile);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], json!(true));
        assert!(body["chat_template_kwargs"].get("reasoning_effort").is_none());

        // And with neither switch, the template is told nothing at all rather
        // than being handed an empty object that says the caller spoke.
        let none = jynuu_core::profile::ModelProfile::default();
        let body = chat_body(&request_with(ReasoningEffort::Xhigh), false, &none);
        assert!(body.get("chat_template_kwargs").is_none());
        assert!(
            body.get("reasoning_budget").is_none(),
            "a model that cannot think has no budget to spend"
        );
    }

    /// The engine's own default is -1, unrestricted, so the ceiling has to be
    /// on the command line. A body field is a request; this is a guarantee.
    #[test]
    fn the_engine_is_started_with_a_thinking_ceiling() {
        let line = args(&config(false, None, 12));
        let at = line
            .iter()
            .position(|arg| arg == "--reasoning-budget")
            .expect("the ceiling is passed");
        assert_eq!(line[at + 1], THINK_BUDGET_CEILING.to_string());

        let message = line
            .iter()
            .position(|arg| arg == "--reasoning-budget-message")
            .expect("the message is passed");
        assert_eq!(line[message + 1], THINK_BUDGET_MESSAGE);
        assert!(
            !THINK_BUDGET_MESSAGE.is_empty(),
            "without a message a cut-off thought returns nothing at all"
        );
    }

    /// The bug this exists for: a zero `reasoning_budget` was sent so that "do
    /// not think" would reach the engine, and the engine rendered it as
    /// `reasoning_effort: 'none'`, which the template rejects with a 500. Every
    /// call made with thinking off failed that way - including every call at
    /// all once the user chose "off".
    #[test]
    fn thinking_off_is_not_sent_as_a_zero_budget() {
        let profile = jynuu_core::profile::ModelProfile {
            honours_effort: true,
            honours_thinking_switch: true,
            ..jynuu_core::profile::ModelProfile::default()
        };
        let request = ChatRequest::new(Purpose::Note, vec![ChatMessage::user("hi")])
            .with_effort(ReasoningEffort::Off)
            .with_thinking_budget(0);
        let body = chat_body(&request, false, &profile);

        assert!(
            body.get("reasoning_budget").is_none(),
            "a zero budget becomes reasoning_effort 'none' inside the engine: {body}"
        );
        assert_eq!(
            body["chat_template_kwargs"]["enable_thinking"],
            json!(false),
            "off still has to reach the template, by the switch it understands"
        );
    }

    /// The bug this exists for: the client carried one flat 900s deadline, and
    /// `reqwest` applies it to the whole streamed body. An answer allowed 16,384
    /// tokens was therefore killed at 900s - about 7,650 tokens at the floor
    /// rate - after the plan had already spent minutes producing evidence. The
    /// deadline has to cover the budget it is bounding, or the budget is a lie.
    #[test]
    fn a_calls_deadline_covers_the_tokens_it_was_allowed() {
        let budget = jynuu_core::config::MAX_TOKENS;
        let allowed = call_timeout(budget);
        let implied = Duration::from_secs_f64(budget as f64 / FLOOR_TOKENS_PER_SECOND);

        assert!(
            allowed >= implied,
            "{allowed:?} is tighter than the {implied:?} that {budget} tokens cost at the floor rate"
        );
        assert!(
            allowed > Duration::from_secs(900),
            "the old flat deadline could not hold this budget, which is what cut the answer off"
        );
    }

    /// It also has to come down: a 44-token note must not be given an hour,
    /// because a wedged engine should be noticed quickly on a call that was
    /// never going to take long.
    #[test]
    fn a_small_calls_deadline_follows_its_budget_down() {
        let note = call_timeout(jynuu_core::config::MAX_TOKENS_AGENT_NOTE);
        let plan = call_timeout(jynuu_core::config::MAX_TOKENS_PLAN);

        assert!(note < plan, "a note is not a plan");
        assert!(
            note >= PROMPT_ALLOWANCE,
            "a small call still has to pay for its prompt"
        );
    }

    /// Silence means two different things, and the watchdog has to tell them
    /// apart: prefill is silent while it works, decoding is not. A single
    /// patience value either kills a slow prefill or waits forever on a stuck
    /// engine.
    #[test]
    fn the_stream_patience_is_wider_before_the_first_byte() {
        assert!(
            STREAM_FIRST_CHUNK > STREAM_STALL,
            "prefill is allowed to take longer than a gap between tokens"
        );
        assert!(
            STREAM_STALL >= Duration::from_secs(60),
            "a model may pause between chunks without being wedged"
        );
    }

    /// The plan the planner produces for this machine, in the shape the engine
    /// is started with. Every flag here was measured, and the numbers came from
    /// runs on the real 35B - so the test asserts the plan *reaches* the command
    /// line, which is the step that was missing while the planner was built and
    /// the engine still started at 13 tok/s.
    #[test]
    fn the_measured_plan_reaches_the_command_line() {
        let plan = crate::planner::ExecutionPlan {
            gpu_layers: crate::planner::ALL_LAYERS,
            cpu_moe_layers: 41,
            moe_cache_mib: 3_072,
            stream_from_disk: true,
            draft_mtp: true,
            context: 8_192,
            resident_mb: 10_063,
        };
        let config = config(false, None, 0);
        let line = planned_line(&config, &roomy(plan.context), Some(&plan), None);
        let value = |flag: &str| {
            let at = line
                .iter()
                .position(|arg| arg == flag)
                .unwrap_or_else(|| panic!("{flag} is missing from {line:?}"));
            line[at + 1].clone()
        };

        assert_eq!(
            value("-ngl"),
            crate::planner::ALL_LAYERS.to_string(),
            "the attention layers go to the card, which `offload_layers` refuses to do \
             for a model whose whole file does not fit"
        );
        assert_eq!(value("--n-cpu-moe"), "41", "every layer's experts stay in RAM");
        assert_eq!(value("--moe-cache-mib"), "3072");
        assert_eq!(value("--spec-type"), "draft-mtp");
        assert_eq!(value("--spec-draft-n-max"), "2");
        assert_eq!(value("--load-mode"), "mmap");
        assert_eq!(value("--lazy-mode"), "on");
    }

    /// `--spec-type` may be given once. A plan that drafted with the MTP head
    /// while the user had configured a draft model would write the flag twice,
    /// and the second one would silently win - the engine would draft with a
    /// head the user did not choose.
    #[test]
    fn a_configured_draft_model_is_not_overridden_by_the_plan() {
        let dir = std::env::temp_dir().join(format!("jynuu-draft-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("target.gguf");
        let draft = dir.join("draft.gguf");
        std::fs::write(&target, vec![0u8; 4_096]).unwrap();
        std::fs::write(&draft, vec![0u8; 512]).unwrap();

        let mut config = config(false, None, 0);
        config.draft_model = Some(draft.clone());
        let plan = crate::planner::ExecutionPlan {
            gpu_layers: crate::planner::ALL_LAYERS,
            cpu_moe_layers: 41,
            moe_cache_mib: 0,
            stream_from_disk: true,
            draft_mtp: true,
            context: 4_096,
            resident_mb: 0,
        };
        let line = engine_args_with(
            &config,
            &target,
            9000,
            plan.gpu_layers,
            &roomy(plan.context),
            Some(&plan),
            None,
        )
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect::<Vec<_>>();
        let _ = std::fs::remove_dir_all(&dir);

        let kinds: Vec<&String> = line
            .iter()
            .enumerate()
            .filter(|(at, _)| *at > 0 && line[at - 1] == "--spec-type")
            .map(|(_, arg)| arg)
            .collect();
        assert_eq!(
            kinds.len(),
            1,
            "`--spec-type` must be written once, got {kinds:?}"
        );
        assert_eq!(kinds[0], "draft-simple", "the configured model wins over MTP");
    }

    #[test]
    fn the_runtime_folder_follows_the_build_and_the_vendor() {
        use jynuu_core::config::BuildVariant;
        use jynuu_core::gpu::GpuVendor;
        match jynuu_core::config::BUILD_VARIANT {
            BuildVariant::Cpu => {
                // A CPU-only build only ever looks at the CPU folder, even on
                // a machine with a card.
                assert_eq!(runtime_dirs(false, GpuVendor::Nvidia), &["bin-cpu"]);
                assert_eq!(runtime_dirs(false, GpuVendor::Amd), &["bin-cpu"]);
            }
            BuildVariant::Cuda => {
                // The CUDA installer bundles and asks only for the CUDA runtime.
                assert_eq!(runtime_dirs(false, GpuVendor::Nvidia), &["bin-cuda"]);
                assert_eq!(runtime_dirs(false, GpuVendor::Amd), &["bin-cuda"]);
            }
            BuildVariant::Gpu => {
                assert_eq!(runtime_dirs(true, GpuVendor::Nvidia), &["bin-cpu"]);
                assert_eq!(runtime_dirs(true, GpuVendor::Amd), &["bin-cpu"]);
                // The universal GPU build asks for the vendor's backend first
                // and keeps Vulkan as the fallback every GPU driver exposes.
                assert_eq!(
                    runtime_dirs(false, GpuVendor::Nvidia),
                    &["bin-cuda", "bin-vulkan"]
                );
                assert_eq!(
                    runtime_dirs(false, GpuVendor::Amd),
                    &["bin-rocm", "bin-vulkan"]
                );
                assert_eq!(runtime_dirs(false, GpuVendor::Other), &["bin-vulkan"]);
                assert_eq!(runtime_dirs(false, GpuVendor::None), &["bin-vulkan"]);
            }
        }
    }
}

/// FNV-1a over every message, so two calls that would share a prefix can be
/// compared from a log line.
fn digest(messages: &[ChatMessage]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for message in messages {
        for byte in message.role.as_bytes().iter().chain(message.content.as_bytes()) {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

#[cfg(test)]
mod recovery_tests {
    use super::*;

    #[test]
    fn a_context_limit_rejection_is_translated_and_its_limit_parsed() {
        let body = r#"{"error":{"code":400,"message":"the request exceeds the available context size (4096 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":5000,"n_ctx":4096}}"#;
        let error = server_error(reqwest::StatusCode::BAD_REQUEST, body);
        assert!(
            matches!(error, LoaderError::InputContextExceeded(_)),
            "a positively identified context rejection is typed: {error}"
        );
        assert_eq!(reported_context_limit(body), Some(4096));
        let prose = "request (5000 tokens) exceeds the available context size (8192 tokens)";
        assert_eq!(reported_context_limit(prose), Some(8192));
    }

    #[test]
    fn an_allocation_failure_is_not_prompt_overflow() {
        let body = r#"{"error":{"code":500,"message":"failed to allocate compute buffer"}}"#;
        let error = server_error(reqwest::StatusCode::INTERNAL_SERVER_ERROR, body);
        assert!(matches!(error, LoaderError::OutOfMemory(_)), "{error}");
        assert!(!matches!(error, LoaderError::InputContextExceeded(_)));
    }

    #[test]
    fn an_ordinary_server_error_stays_a_plain_model_error() {
        let body = r#"{"error":{"code":400,"message":"invalid json body"}}"#;
        let error = server_error(reqwest::StatusCode::BAD_REQUEST, body);
        assert!(matches!(error, LoaderError::Model(_)), "{error}");
        assert_eq!(reported_context_limit(body), None);
    }
}
