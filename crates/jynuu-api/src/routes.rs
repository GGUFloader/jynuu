//! The REST surface. Every route the UI calls, and nothing it does not.

use crate::state::AppState;
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use jynuu_core::catalog::default_entry;
use jynuu_core::config::{ReasoningEffort, RECENT_WORKSPACES};
use jynuu_core::{identify_model, modes, presets};
use jynuu_protocol::{ModeInfo, ModelStatus, PresetInfo, ResourceReading, ServerEvent};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashSet;
use std::path::{Path as FsPath, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/health", get(health))
        .route("/api/version", get(version))
        .route("/api/model/status", get(model_status))
        .route("/api/models", get(model_list))
        .route("/api/models/folder", get(models_folder).post(set_models_folder))
        .route("/api/models/pick-folder", post(pick_models_folder))
        .route("/api/model/load", post(model_load))
        .route("/api/model/unload", post(model_unload))
        .route("/api/model/download", get(download_state).post(model_download))
        .route("/api/model/download/cancel", post(model_download_cancel))
        .route("/api/tools", get(tools))
        .route("/api/tools/toggle", post(toggle_tool))
        .route("/api/presets", get(preset_list))
        .route("/api/thinking", get(thinking_levels))
        .route("/api/agent/mode", get(agent_mode))
        .route("/api/system/resources", get(resources))
        .route("/api/sessions", get(list_sessions).post(create_session))
        .route("/api/sessions/{id}", get(get_session).delete(delete_session))
        .route("/api/sessions/{id}/messages", get(list_messages).post(append_message))
        .route("/api/sessions/{id}/run", get(session_run))
        .route("/api/sessions/{id}/context", get(session_context))
        .route("/api/context/usage", get(context_usage))
        .route("/api/files", get(list_files))
        .route("/api/files/raw", get(raw_file))
        .route("/api/workspace", get(workspace_info).post(set_workspace))
        .route("/api/workspace/recent", get(recent_workspaces))
        .route("/api/workspace/pick", post(pick_workspace))
        .route("/api/tasks", get(task_list))
        .route("/api/tasks/{id}", get(task_get))
        .route("/api/tasks/{id}/control", post(task_control))
        .route("/api/feedback", post(feedback))
        .route("/api/shutdown", post(shutdown))
}

// ---------------------------------------------------------------------------
// Durable tasks
// ---------------------------------------------------------------------------

/// Every task, newest first.
///
/// The socket carries the same information as a snapshot on connect, so this
/// route is for a client that is not on the socket: a script, a test, or the
/// window reloading its panel without reconnecting.
async fn task_list(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(json!({ "tasks": state.tasks.snapshot() }))
}

async fn task_get(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    match state.tasks.view(&id) {
        Some(view) => Json(json!(view)).into_response(),
        None => (StatusCode::NOT_FOUND, Json(json!({ "error": "no such task" }))).into_response(),
    }
}

#[derive(Deserialize)]
struct ControlBody {
    action: jynuu_protocol::TaskAction,
}

/// Pause, resume, cancel, or re-read a task.
///
/// A `POST` with the verb in the body rather than four routes, because these
/// four are the same request: "make this task be in this state". Four routes
/// would be four places to forget the same validation.
async fn task_control(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(body): Json<ControlBody>,
) -> Response {
    match state.tasks.control(&id, body.action) {
        Ok(Some(view)) => Json(json!(view)).into_response(),
        Ok(None) => Json(json!({ "ok": true })).into_response(),
        Err(message) => {
            // A refused control is the user's request meeting a rule, not a
            // broken server: 409 says "this cannot be done to this task now",
            // which is exactly what happened.
            (StatusCode::CONFLICT, Json(json!({ "error": message }))).into_response()
        }
    }
}

// ---------------------------------------------------------------------------
// Basics
// ---------------------------------------------------------------------------

async fn health() -> Json<serde_json::Value> {
    Json(json!({"ok": true, "app": jynuu_core::config::APP_NAME}))
}

async fn version() -> Json<serde_json::Value> {
    Json(json!({
        "version": jynuu_core::config::APP_VERSION,
        "protocol": jynuu_protocol::PROTOCOL_VERSION,
        "model": default_entry().label,
        // Named here because the feedback form quotes them, and a bug report
        // that says "windows" is worth more than one that says nothing.
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
    }))
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

async fn model_status(State(state): State<Arc<AppState>>) -> Json<ModelStatus> {
    Json(state.manager.status().await)
}

/// One row of the model picker.
#[derive(serde::Serialize)]
struct ModelChoice {
    path: String,
    /// The file stem, or the model's own name for a file not yet on disk.
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    quant: Option<String>,
    /// The file the engine is running right now. Not "the file this build
    /// would prefer": a row that says it is running while the header says no
    /// model is loaded is a row whose click is skipped, and that is how the
    /// picker came to do nothing at all after an unload.
    selected: bool,
    /// Not on disk yet; choosing it downloads it instead of loading it.
    downloadable: bool,
    /// The catalogue id, so a row can ask for its own download. `None` for a
    /// file that is on disk but is not what the catalogue would fetch.
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    /// What the whole model weighs, shards included, when it is not on disk
    /// yet: a 35 GB download is a decision, and the picker is where it is made.
    #[serde(skip_serializing_if = "Option::is_none")]
    bytes: Option<u64>,
}

async fn model_list(State(state): State<Arc<AppState>>) -> Json<Vec<ModelChoice>> {
    let loaded = state.manager.status().await.path;
    let models_dir = state.models_dir().await;
    Json(model_choices(&models_dir, loaded.as_deref()))
}

/// The models folder, as the menu shows it.
#[derive(serde::Serialize)]
struct FolderView {
    path: String,
    name: String,
}

fn folder_view(path: &FsPath) -> FolderView {
    FolderView {
        path: display_path(path),
        name: folder_name(path),
    }
}

async fn models_folder(State(state): State<Arc<AppState>>) -> Json<FolderView> {
    Json(folder_view(&state.models_dir().await))
}

#[derive(Deserialize)]
struct ModelsFolderRequest {
    path: String,
}

async fn set_models_folder(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ModelsFolderRequest>,
) -> Response {
    adopt_models_folder(&state, FsPath::new(request.path.trim())).await
}

#[derive(Deserialize, Default)]
struct PickFolderRequest {
    #[serde(default)]
    title: Option<String>,
}

/// Open the operating system's folder dialog for the models folder. The
/// chosen folder becomes the live models folder (persisted in
/// `models_dir.txt`), so models can live on another drive instead of the
/// system drive the default `%APPDATA%` folder sits on. A cancelled dialog is
/// `null`.
async fn pick_models_folder(
    State(state): State<Arc<AppState>>,
    body: Option<Json<PickFolderRequest>>,
) -> Response {
    if cfg!(test) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "the folder dialog is not available in tests"})),
        )
            .into_response();
    }
    if state.picking_folder.swap(true, Ordering::SeqCst) {
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "a folder dialog is already open"})),
        )
            .into_response();
    }
    let title = body
        .and_then(|Json(request)| request.title)
        .filter(|title| !title.trim().is_empty())
        .unwrap_or_else(|| "Select the models folder".to_string());
    let current = state.models_dir().await;
    let picked = tokio::task::spawn_blocking(move || {
        rfd::FileDialog::new()
            .set_title(title)
            .set_directory(&current)
            .pick_folder()
    })
    .await;
    state.picking_folder.store(false, Ordering::SeqCst);
    match picked {
        Ok(Some(folder)) => adopt_models_folder(&state, &folder).await,
        Ok(None) => Json(Option::<FolderView>::None).into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "the folder dialog closed unexpectedly"})),
        )
            .into_response(),
    }
}

/// Validate one folder and make it the live models folder. Shared by the path
/// request and the native dialog so both refuse the same things. A running
/// download pins the folder it started in until it is cancelled or finishes.
async fn adopt_models_folder(state: &Arc<AppState>, requested: &FsPath) -> Response {
    let shown = display_path(requested);
    if !requested.is_absolute() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": format!("choose an absolute folder path: {shown}")})),
        )
            .into_response();
    }
    let canonical = match requested.canonicalize() {
        Ok(path) => path,
        Err(_) => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"error": format!("folder not found: {shown}")})),
            )
                .into_response();
        }
    };
    if !canonical.is_dir() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": format!("not a folder: {shown}")})),
        )
            .into_response();
    }
    if state.download.lock().await.downloading {
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "stop the model download before changing the models folder"})),
        )
            .into_response();
    }
    let view = folder_view(&canonical);
    // Store the readable form (no `\\?\` prefix), the way a person writes it
    // and the way llama.cpp can open a file in it: paths built from this
    // folder (the picker rows, the default load, a download target) are then
    // readable everywhere instead of carrying a verbatim prefix to the engine.
    state.config.remember_models_dir(FsPath::new(&view.path));
    *state.models_dir.write().await = PathBuf::from(&view.path);
    Json(view).into_response()
}

async fn download_state(
    State(state): State<Arc<AppState>>,
) -> Json<crate::download::DownloadProgress> {
    Json(state.download.lock().await.clone())
}

#[derive(Deserialize, Default)]
struct DownloadRequest {
    #[serde(default)]
    model: Option<String>,
}

async fn model_download(
    State(state): State<Arc<AppState>>,
    body: Option<Json<DownloadRequest>>,
) -> Response {
    let model = body.and_then(|Json(request)| request.model);
    match crate::download::start(state, model).await {
        Ok(()) => (StatusCode::ACCEPTED, Json(json!({"started": true}))).into_response(),
        Err(error) => (
            StatusCode::CONFLICT,
            Json(json!({"error": error})),
        )
            .into_response(),
    }
}

async fn model_download_cancel(State(state): State<Arc<AppState>>) -> Response {
    match crate::download::cancel(&state).await {
        Ok(()) => (StatusCode::ACCEPTED, Json(json!({"cancelling": true}))).into_response(),
        Err(error) => (
            StatusCode::CONFLICT,
            Json(json!({"error": error})),
        )
            .into_response(),
    }
}

/// The files the picker offers: every `.gguf` in the models folder that the
/// load gate accepts, plus the file already loaded even when it lives
/// somewhere else, plus every model the catalogue offers that is not on disk
/// yet. A file this build would refuse at load time is not offered, because a
/// choice that fails is not a choice.
///
/// Only the first shard of a split model is a row: the gate refuses the rest,
/// and a row for the back half of a model could only ever fail.
fn model_choices(models_dir: &FsPath, loaded: Option<&str>) -> Vec<ModelChoice> {
    let models_dir = jynuu_core::config::plain_path(models_dir);
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&models_dir)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok().map(|entry| jynuu_core::config::plain_path(&entry.path())))
                .filter(|path| identify_model(path).is_some())
                .collect()
        })
        .unwrap_or_default();
    if let Some(loaded) = loaded {
        let loaded = jynuu_core::config::plain_path(FsPath::new(loaded));
        if loaded.is_file() && !paths.contains(&loaded) {
            paths.push(loaded);
        }
    }
    // Every model the catalogue offers is offered here even when it is not on
    // disk: the picker is where a person downloads it, and an app that cannot
    // name the files it needs is only telling them to go find them themselves.
    let missing: Vec<&'static jynuu_core::catalog::CatalogEntry> = jynuu_core::catalog::CATALOG
        .iter()
        .filter(|entry| !jynuu_core::catalog::entry_present(&models_dir, entry))
        .collect();
    for entry in &missing {
        paths.push(jynuu_core::catalog::entry_path(&models_dir, entry));
    }
    // Catalogue order, then the packing stock llama.cpp can read, then the
    // name: the list reads the same way on every launch instead of following
    // the folder's own order.
    paths.sort_by_key(|path| jynuu_core::catalog::preference_key(path));
    // What is running, and nothing else. This used to fall back to the
    // preferred file when nothing was loaded, so the row a person had to click
    // to start anything was already marked as running - and `choose` skips the
    // running row, because re-choosing it is not a reload. The picker then
    // answered every click with nothing, which is exactly what it was reported
    // to do.
    let selected = loaded
        .map(|path| jynuu_core::config::plain_path(FsPath::new(path)))
        .filter(|path| path.is_file())
        .map(|path| path.display().to_string());
    paths
        .into_iter()
        .map(|path| {
            let shown = path.display().to_string();
            let downloadable = !path.is_file();
            // A row is the catalogue's when the catalogue would fetch exactly
            // this file; a quant the catalogue does not publish is on disk and
            // loadable, but it is not what a download would produce.
            let entry = jynuu_core::catalog::entry_for_path(&path).filter(|entry| {
                jynuu_core::catalog::entry_path(&models_dir, entry) == path
            });
            ModelChoice {
                // The catalogue's own name, before and after the download: a
                // row that renames itself once the file lands is a row the
                // reader has to find again.
                name: match entry {
                    Some(entry) => entry.label.to_string(),
                    None => path
                        .file_stem()
                        .map(|stem| stem.to_string_lossy().to_string())
                        .unwrap_or_default(),
                },
                quant: identify_model(&path).map(|identity| identity.quant),
                selected: !downloadable
                    && selected
                        .as_deref()
                        .is_some_and(|running| path_key(running) == path_key(&shown)),
                downloadable,
                model: entry.map(|entry| entry.id.to_string()),
                bytes: entry
                    .filter(|_| downloadable)
                    .map(jynuu_core::catalog::entry_bytes),
                path: shown,
            }
        })
        .collect()
}

#[derive(Deserialize)]
struct LoadRequest {
    #[serde(default)]
    path: Option<String>,
}

/// The model a load with no path should start: the first supported file in
/// the live models folder (the one chosen in the model menu), falling back to
/// the remembered/configured model when that folder holds none.
async fn default_model_in_folder(state: &Arc<AppState>) -> Option<PathBuf> {
    let mut config = state.config.clone();
    config.models_dir = jynuu_core::config::plain_path(&state.models_dir().await);
    config.model_path = None;
    config.discover_model().or_else(|| state.config.discover_model())
}

async fn model_load(
    State(state): State<Arc<AppState>>,
    Json(request): Json<LoadRequest>,
) -> Response {
    // Mock mode ignores the path on purpose: there is no engine to load
    // anything into. Say so instead of answering "loaded" with the mock
    // status, which made a real model's Load click look like a no-op.
    if state.config.mock_model {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": "This app is running in mock mode (started with mock). \
                          Close it and start Jynuu without mock to load a real model."
            })),
        )
            .into_response();
    }
    let path = match request.path {
        Some(path) if !path.trim().is_empty() => Some(PathBuf::from(path)),
        _ => default_model_in_folder(&state).await,
    };
    match state.manager.load(path).await {
        Ok(status) => {
            // The window that asked gets this as its answer; every other window
            // - and this one, if the load outlived the request - learns it here.
            announce(&state, ServerEvent::ModelStatus { status: status.clone() });
            // A load threw the prompt cache away with the engine, so the next
            // turn would pay the cold prefill after Enter. Read it back now.
            let warming = state.clone();
            tokio::spawn(async move { warming.warm_prefix().await });
            Json(status).into_response()
        }
        Err(error) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn model_unload(State(state): State<Arc<AppState>>) -> Response {
    match state.manager.unload().await {
        Ok(()) => {
            let status = state.manager.status().await;
            announce(&state, ServerEvent::ModelStatus { status: status.clone() });
            Json(status).into_response()
        }
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

// ---------------------------------------------------------------------------
// Tools and modes
// ---------------------------------------------------------------------------

async fn tools(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let registry = state.registry.read().await;
    Json(json!({
        "tools": registry.catalog(),
        "active": registry.active_names(),
        "forced": jynuu_agent::DEFAULT_ACTIVE_TOOLS,
        "defaults_version": jynuu_agent::TOOLS_DEFAULTS_VERSION,
    }))
}

#[derive(Deserialize)]
struct ToggleRequest {
    name: String,
    active: bool,
}

async fn toggle_tool(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ToggleRequest>,
) -> Response {
    let mut registry = state.registry.write().await;
    match registry.set_active(&request.name, request.active) {
        Ok(()) => Json(json!({"active": registry.active_names()})).into_response(),
        Err(error) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": error})),
        )
            .into_response(),
    }
}

async fn preset_list() -> Json<Vec<PresetInfo>> {
    Json(
        presets::all()
            .into_iter()
            .map(|preset| PresetInfo {
                id: preset.id.to_string(),
                name: preset.name.to_string(),
                description: preset.description.to_string(),
                max_steps: preset.step_budget(),
                allowed_tools: presets::preset_tools(&preset),
                blocked_tools: preset.blocked_tools.iter().map(|t| t.to_string()).collect(),
            })
            .collect(),
    )
}

/// The thinking levels this build offers, cheapest first.
///
/// The list is read from `ReasoningEffort`, which is where the template's own
/// accepted values live, so the menu and the engine cannot disagree about what
/// exists. It is then narrowed to what the *loaded model* can tell apart - see
/// `levels_for`.
async fn thinking_levels(
    State(state): State<Arc<AppState>>,
) -> Json<Vec<jynuu_protocol::ThinkingLevel>> {
    let profile = state.manager.profile().await;
    Json(
        levels_for(profile.as_ref())
            .into_iter()
            .map(|effort| jynuu_protocol::ThinkingLevel {
                id: effort.as_str().to_string(),
                name: effort.name().to_string(),
                description: effort.description().to_string(),
                default: effort == state.config.reasoning_effort,
            })
            .collect(),
    )
}

/// The levels a model can actually distinguish.
///
/// A template that reads `reasoning_effort` gets the whole ladder. One that
/// reads only `enable_thinking` gets two rungs, because off and on is the whole
/// of what it can express - offering four levels it cannot tell apart is four
/// settings that all do the same thing. A model with neither gets nothing, and
/// the UI draws no control at all rather than one that moves nothing.
///
/// `None` - nothing loaded - gets the full ladder, because a control that
/// disappeared every time the engine restarted would be worse than one that is
/// briefly optimistic.
fn levels_for(profile: Option<&jynuu_core::profile::ModelProfile>) -> Vec<ReasoningEffort> {
    match profile {
        // The model decides, not this table: a template that validates against
        // `('xhigh','high','low','off')` must not be offered a `medium` it will
        // raise on, and one that reads only `enable_thinking` must not be
        // offered four levels it cannot tell apart.
        Some(profile) if profile.honours_effort => profile.distinct_levels(),
        Some(profile) if profile.honours_thinking_switch => {
            vec![ReasoningEffort::Off, ReasoningEffort::Medium]
        }
        Some(_) => Vec::new(),
        None => ReasoningEffort::all().to_vec(),
    }
}

#[derive(Deserialize)]
struct ModeQuery {
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    preset: Option<String>,
}

async fn agent_mode(
    State(state): State<Arc<AppState>>,
    Query(query): Query<ModeQuery>,
) -> Json<ModeInfo> {
    let workspace = state.workspace().await;
    // Every mode the folder's own files speak for, code included: a reader
    // looking at the chip can see why a folder resolved the way it did.
    let counts = modes::workspace_counts(&workspace);
    let pinned = query
        .preset
        .as_deref()
        .filter(|preset| !preset.is_empty() && *preset != "auto");
    match pinned {
        Some(preset) if presets::get(preset).is_some() => Json(ModeInfo {
            preset: preset.to_string(),
            source: "pinned".to_string(),
            counts,
        }),
        _ => {
            let resolved = modes::resolve_mode(
                &workspace,
                query.message.as_deref().unwrap_or(""),
                query.session_id.as_deref(),
            );
            Json(ModeInfo {
                preset: resolved.mode,
                source: resolved.source,
                counts,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Resources
// ---------------------------------------------------------------------------

async fn resources(State(state): State<Arc<AppState>>) -> Json<ResourceReading> {
    let mut system = match sysinfo::System::new() {
        Ok(system) => system,
        Err(_) => {
            return Json(ResourceReading {
                cpu_percent: None,
                ram_used_gb: None,
                ram_total_gb: None,
                vram_used_gb: None,
                vram_total_gb: None,
                decode_tps: state.manager.decode_tps(),
            })
        }
    };
    system.refresh_cpu_usage();
    system.refresh_memory();
    let cpu_percent = Some(system.global_cpu_usage() as f64);
    let ram_used_gb = Some(system.used_memory() as f64 / 1024.0 / 1024.0 / 1024.0);
    let ram_total_gb = Some(system.total_memory() as f64 / 1024.0 / 1024.0 / 1024.0);
    let vram = jynuu_core::gpu::nvidia_vram();
    Json(ResourceReading {
        cpu_percent,
        ram_used_gb,
        ram_total_gb,
        // `None`, never 0: a meter drawn at zero asserts the card is free.
        vram_used_gb: vram.map(|v| v.used_gb),
        vram_total_gb: vram.map(|v| v.total_gb),
        decode_tps: state.manager.decode_tps(),
    })
}

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------

async fn list_sessions(State(state): State<Arc<AppState>>) -> Response {
    match state.store.list_sessions() {
        Ok(sessions) => Json(sessions).into_response(),
        Err(error) => server_error(error),
    }
}

#[derive(Deserialize)]
struct CreateSession {
    #[serde(default)]
    workspace: Option<String>,
    #[serde(default)]
    mode: Option<String>,
}

async fn create_session(
    State(state): State<Arc<AppState>>,
    Json(request): Json<CreateSession>,
) -> Response {
    let workspace = match request.workspace {
        Some(workspace) => workspace,
        None => state.workspace().await.display().to_string(),
    };
    let mode = request
        .mode
        .unwrap_or_else(|| presets::DEFAULT_PRESET_ID.to_string());
    match state.store.create_session(&workspace, &mode) {
        Ok(session) => Json(session).into_response(),
        Err(error) => server_error(error),
    }
}

async fn get_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.store.get_session(&id) {
        Ok(Some(session)) => Json(session).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "session not found"})),
        )
            .into_response(),
        Err(error) => server_error(error),
    }
}

async fn delete_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.store.delete_session(&id) {
        Ok(true) => Json(json!({"deleted": true})).into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "session not found"})),
        )
            .into_response(),
        Err(error) => server_error(error),
    }
}

/// What an unfinished run of this conversation would continue.
///
/// The resume itself is a `ClientEvent::AgentStart` with `resume: true`, and a
/// flag only a hand-written client can set is a feature the app cannot use. So
/// the window asks this before it draws the composer and after every turn, and
/// offers a Resume control when there is work left.
///
/// `resumable: false` is the answer for a session with nothing to continue -
/// never a 404 - because "there is nothing to resume" is the ordinary case and
/// the client's next move is the same either way: draw no control.
async fn session_run(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    let runs = jynuu_agent::run_state::root(&state.config.data_dir);
    match jynuu_agent::run_state::newest_unfinished(&runs, Some(&id)) {
        Some(run) => Json(json!({
            "resumable": true,
            "run_id": run.run_id,
            "status": run.status.as_str(),
            "goal": run.goal,
            // The request the run was started for. The client sends it back as
            // the turn's message so the transcript says what is being continued
            // rather than the word "continue".
            "message": run.message,
            "done": run.done(),
            "failed": run.failed(),
            "total": run.jobs.len(),
        }))
        .into_response(),
        None => Json(json!({"resumable": false})).into_response(),
    }
}

/// The context window as the latest admitted call measured it.
async fn context_usage(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(json!({ "usage": state.hub.latest_usage() }))
}

/// The derived memory view for one session: entries after manual actions,
/// the checkpoint revision and any separately stored optional note. The
/// transcript itself is served by `/messages` and is never modified here.
async fn session_context(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    let checkpoint = state.store.load_checkpoint(&id).ok().flatten();
    let view = checkpoint.as_ref().and_then(|stored| {
        serde_json::from_str::<jynuu_agent::context::checkpoint::Checkpoint>(
            &stored.checkpoint_json,
        )
        .ok()
    });
    let entries = view
        .as_ref()
        .map(jynuu_agent::context::checkpoint::memory_entries)
        .unwrap_or_default();
    let revision = checkpoint.as_ref().map(|stored| stored.revision).unwrap_or(0);
    let note = state
        .store
        .load_note(&id)
        .ok()
        .flatten()
        .and_then(|stored| {
            let note = serde_json::from_str::<jynuu_protocol::OptionalContextNote>(
                &stored.note_json,
            )
            .ok()?;
            (note.checkpoint_revision == revision).then_some(note)
        });
    Json(json!({
        "session_id": id,
        "checkpoint_revision": revision,
        "entries": entries,
        "note": note,
        "usage": state.hub.latest_usage(),
    }))
    .into_response()
}

async fn list_messages(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    match state.store.list_messages(&id) {
        Ok(messages) => Json(messages).into_response(),
        Err(error) => server_error(error),
    }
}

#[derive(Deserialize)]
struct AppendMessage {
    role: String,
    content: String,
    #[serde(default)]
    plan: Option<jynuu_protocol::Plan>,
    #[serde(default)]
    plan_goal: Option<String>,
    #[serde(default)]
    steps: serde_json::Value,
}

async fn append_message(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(request): Json<AppendMessage>,
) -> Response {
    if state.store.get_session(&id).ok().flatten().is_none() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "session not found"})),
        )
            .into_response();
    }
    match state.store.append_message(
        &id,
        &request.role,
        &request.content,
        request.plan.as_ref(),
        request.plan_goal.as_deref(),
        &request.steps,
    ) {
        Ok(message) => Json(message).into_response(),
        Err(error) => server_error(error),
    }
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct FileQuery {
    #[serde(default)]
    path: Option<String>,
}

#[derive(serde::Serialize)]
struct FileEntry {
    name: String,
    path: String,
    directory: bool,
    size: u64,
}

async fn list_files(
    State(state): State<Arc<AppState>>,
    Query(query): Query<FileQuery>,
) -> Response {
    let root = state.workspace().await;
    let raw = query.path.unwrap_or_default();
    let resolved = if raw.trim().is_empty() {
        root.clone()
    } else {
        let candidate = std::path::Path::new(&raw);
        if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            root.join(candidate)
        }
    };
    // The file tree is a view of the workspace, so it refuses to walk out of it.
    let root_abs = root.canonicalize().unwrap_or(root.clone());
    let target_abs = resolved.canonicalize().unwrap_or(resolved.clone());
    if !target_abs.starts_with(&root_abs) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"error": "path escapes the workspace"})),
        )
            .into_response();
    }
    let Ok(entries) = std::fs::read_dir(&target_abs) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "directory not found"})),
        )
            .into_response();
    };
    let mut files: Vec<FileEntry> = entries
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            let metadata = entry.metadata().ok()?;
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                return None;
            }
            let relative = entry
                .path()
                .strip_prefix(&root_abs)
                .ok()
                .map(|path| path.to_string_lossy().replace('\\', "/"))
                .unwrap_or(name.clone());
            Some(FileEntry {
                name,
                path: relative,
                directory: metadata.is_dir(),
                size: metadata.len(),
            })
        })
        .collect();
    files.sort_by(|a, b| {
        b.directory
            .cmp(&a.directory)
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    Json(json!({"path": raw, "entries": files})).into_response()
}

async fn raw_file(
    State(state): State<Arc<AppState>>,
    Query(query): Query<FileQuery>,
) -> Response {
    let root = state.workspace().await;
    let raw = query.path.unwrap_or_default();
    // The same resolver every tool uses, rather than a second one written
    // here. The copy this replaced fell back to a non-canonical root when
    // `canonicalize` failed, and then compared a canonical target against it:
    // a workspace reached through a symlink rejected its own files. The sandbox
    // resolver compares canonical against canonical, and checks the lexical
    // form first so a `..` cannot reach a file the canonical form would allow.
    let resolved = match jynuu_agent::tools::sandbox::resolve_workspace(&root, &raw) {
        Ok(path) => path,
        Err(_) => {
            return (StatusCode::FORBIDDEN, "path escapes the workspace").into_response();
        }
    };
    let target_abs = match resolved.canonicalize() {
        Ok(path) => path,
        Err(_) => {
            return (StatusCode::NOT_FOUND, "file not found").into_response();
        }
    };
    let extension = target_abs
        .extension()
        .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    // State the media type rather than sniffing it, and serve only what a
    // browser can draw - never HTML or SVG, which would execute in this origin.
    let media_type = match extension.as_str() {
        "pdf" => "application/pdf",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "txt" | "md" | "rs" | "py" | "toml" | "json" | "csv" => "text/plain; charset=utf-8",
        _ => {
            return (
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "this file type is not served raw; read it as text instead",
            )
                .into_response();
        }
    };
    match std::fs::read(&target_abs) {
        Ok(bytes) => {
            let mut response = bytes.into_response();
            response
                .headers_mut()
                .insert(header::CONTENT_TYPE, HeaderValue::from_static(media_type));
            response
        }
        Err(error) => (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response(),
    }
}

// ---------------------------------------------------------------------------
// Workspace
// ---------------------------------------------------------------------------

#[derive(serde::Serialize)]
pub struct WorkspaceView {
    pub path: String,
    pub name: String,
}

#[derive(Deserialize)]
struct WorkspaceRequest {
    path: String,
}

fn folder_name(path: &FsPath) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| display_path(path))
}

/// Windows `canonicalize` returns a verbatim path (`\\?\C:\...`). People and
/// the folder browser speak `C:\...`; the prefixes name the same folder, so the
/// app shows and stores the readable form and keeps the verbatim one internal.
fn display_path(path: &FsPath) -> String {
    jynuu_core::config::plain_path(path).display().to_string()
}

async fn workspace_info(State(state): State<Arc<AppState>>) -> Json<WorkspaceView> {
    let root = state.workspace().await;
    Json(WorkspaceView {
        path: display_path(&root),
        name: folder_name(&root),
    })
}

async fn set_workspace(
    State(state): State<Arc<AppState>>,
    Json(request): Json<WorkspaceRequest>,
) -> Response {
    let raw = request.path.trim();
    if raw.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "choose a folder first"})),
        )
            .into_response();
    }
    adopt_workspace(&state, FsPath::new(raw)).await
}

/// The folders the picker offers: the current one first, then the most recent
/// choices. Only folders that still exist are named, so a deleted one cannot
/// look like a place the agent can write.
async fn recent_workspaces(State(state): State<Arc<AppState>>) -> Json<Vec<WorkspaceView>> {
    let current = state.workspace().await;
    let mut seen = HashSet::new();
    let mut views = Vec::new();
    for folder in std::iter::once(current).chain(state.config.recent_workspaces()) {
        let path = display_path(&folder);
        if !seen.insert(path_key(&path)) {
            continue;
        }
        views.push(WorkspaceView {
            name: folder_name(&folder),
            path,
        });
        if views.len() == RECENT_WORKSPACES {
            break;
        }
    }
    Json(views)
}

/// Open the operating system's own folder dialog. The choice comes back as a
/// path; the browser never sees a file and the server stays the only process
/// that can name a folder. A canceled dialog is `null`.
async fn pick_workspace(State(state): State<Arc<AppState>>) -> Response {
    // The test suite has no desktop to show a dialog on. This branch is not
    // compiled into the server binary, so a running app always gets the dialog.
    if cfg!(test) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "the folder dialog is not available in tests"})),
        )
            .into_response();
    }
    if state.picking_folder.swap(true, Ordering::SeqCst) {
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "a folder dialog is already open"})),
        )
            .into_response();
    }
    let picked = tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("Select a workspace folder")
            .pick_folder()
    })
    .await;
    state.picking_folder.store(false, Ordering::SeqCst);
    match picked {
        Ok(Some(folder)) => adopt_workspace(&state, &folder).await,
        Ok(None) => Json(Option::<WorkspaceView>::None).into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "the folder dialog closed unexpectedly"})),
        )
            .into_response(),
    }
}

/// Validate one folder and make it the live root. Shared by the path request
/// and the native dialog so both refuse a file the same way.
async fn adopt_workspace(state: &Arc<AppState>, requested: &FsPath) -> Response {
    let shown = display_path(requested);
    if !requested.is_absolute() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "a workspace path must be absolute"})),
        )
            .into_response();
    }
    let canonical = match requested.canonicalize() {
        Ok(path) => path,
        Err(_) => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"error": format!("folder not found: {shown}")})),
            )
                .into_response();
        }
    };
    if !canonical.is_dir() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": format!("not a folder: {shown}")})),
        )
            .into_response();
    }
    let view = WorkspaceView {
        path: display_path(&canonical),
        name: folder_name(&canonical),
    };
    // Persistence is best-effort: a read-only data directory must not stop a
    // person from working in the folder they chose for this session. The
    // readable form is what goes in the data directory and the transcript.
    state
        .config
        .remember_workspace(FsPath::new(&view.path));
    state.set_workspace(canonical).await;
    announce(
        state,
        ServerEvent::WorkspaceChanged {
            path: view.path.clone(),
        },
    );
    Json(view).into_response()
}

/// Windows folder names are case-insensitive; the recent list should not show
/// `C:\Work` and `c:\work` as two choices.
fn path_key(path: &str) -> String {
    if cfg!(windows) {
        path.to_ascii_lowercase()
    } else {
        path.to_string()
    }
}

// ---------------------------------------------------------------------------
// Shutdown
// ---------------------------------------------------------------------------

/// Stop the app. The engine is unloaded here so a caller that owns the process
/// (the Tauri shell, or `main.rs`) can exit without waiting on a load that may
/// still hold the manager lock, and the signal tells that owner to actually
/// stop serving.
///
/// The answer is sent before the listener closes: `request_shutdown` only sets
/// a flag, and the server stops after this response has been written.
/// Take a report from the feedback form and put it somewhere a maintainer will
/// see it.
///
/// The answer says which of the two happened rather than "ok": the app has to
/// know whether to open a browser tab, so a plain success would leave the
/// reporter with nothing filed and nothing on screen.
async fn feedback(Json(request): Json<crate::feedback::Feedback>) -> Response {
    match crate::feedback::send(&request).await {
        Ok(delivery) => Json(delivery).into_response(),
        Err(error) => (StatusCode::BAD_REQUEST, Json(json!({ "error": error }))).into_response(),
    }
}

async fn shutdown(State(state): State<Arc<AppState>>) -> Response {
    let _ = state.manager.unload().await;
    state.request_shutdown();
    Json(json!({"stopping": true})).into_response()
}

fn server_error(error: jynuu_core::LoaderError) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({"error": error.to_string()})),
    )
        .into_response()
}

/// Broadcast one event to every socket. Used by the run path and by the
/// download hint.
pub fn announce(state: &AppState, event: ServerEvent) {
    state.hub.broadcast(event);
}

/// The download hint the header chip shows when no model is on disk. It names
/// the model the app starts with, and every model the picker can fetch.
pub fn missing_model_hint() -> serde_json::Value {
    json!({
        "filename": default_entry().files[0].filename,
        "url": default_entry().files[0].url,
        "label": default_entry().label,
        "models": jynuu_core::catalog::CATALOG
            .iter()
            .map(|entry| json!({
                "id": entry.id,
                "label": entry.label,
                "bytes": jynuu_core::catalog::entry_bytes(entry),
            }))
            .collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::config::AppConfig;
    use std::fs;

    fn state_with(workspace: &FsPath, data: &FsPath) -> Arc<AppState> {
        fs::create_dir_all(data).unwrap();
        let mut config = AppConfig::from_env();
        config.workspace = workspace.to_path_buf();
        config.data_dir = data.to_path_buf();
        config.mock_model = true;
        crate::create_app(config)
    }

    async fn body(response: Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    // --- the resume offer ---------------------------------------------------

    /// GET `/api/sessions/{id}/run` through the real router, so the route is
    /// proven wired rather than proven to exist.
    async fn get_run(state: Arc<AppState>, id: &str) -> serde_json::Value {
        use tower::ServiceExt;
        let request = axum::http::Request::builder()
            .method("GET")
            .uri(format!("/api/sessions/{id}/run"))
            .header(axum::http::header::ORIGIN, "http://127.0.0.1:8731")
            .header(axum::http::header::HOST, "127.0.0.1:8731")
            .body(axum::body::Body::empty())
            .expect("a valid request");
        body(crate::router(state).oneshot(request).await.expect("a response")).await
    }

    /// A finished job, as the state file would hold it. Built literally rather
    /// than through `Job::of` because that constructor is the agent's own: what
    /// this test is about is the file a previous session left behind, and the
    /// signature is the only part of it the lookup reads.
    fn done_job(number: usize, path: &str) -> jynuu_agent::run_state::Job {
        jynuu_agent::run_state::Job {
            number,
            description: format!("Append to {path}"),
            tool: Some("append_line".into()),
            status: jynuu_protocol::StepStatus::Done,
            signature: format!("append_line:{{\"path\":\"{path}\"}}"),
            verification: Some("l1".into()),
            error: None,
            task: None,
            parameters: None,
            result: None,
        }
    }

    /// A run that stopped at its ceiling is the one a resume is for, and the
    /// window can only offer what this route reports. A conversation with
    /// nothing left is the ordinary case and answers `resumable: false` - never
    /// an error, because the composer asks after every turn.
    #[tokio::test]
    async fn a_stopped_run_is_offered_and_a_conversation_with_nothing_left_is_not() {
        use jynuu_agent::run_state::{self, RunState, RunStatus};
        let root = std::env::temp_dir().join(format!("jynuu-offer-{}", uuid::Uuid::new_v4()));
        let workspace = root.join("ws");
        fs::create_dir_all(&workspace).unwrap();
        let state = state_with(&workspace, &root.join("data"));
        let session = state
            .store
            .create_session(workspace.to_str().unwrap(), "general")
            .unwrap();

        let empty = get_run(state.clone(), &session.id).await;
        assert_eq!(empty["resumable"], false, "a new conversation has no run");

        let runs = run_state::root(&state.config.data_dir);
        let mut run = RunState::begin("run_stopped", Some(session.id.clone()), "append to both");
        run.goal = "Append the review line to both files".into();
        run.status = RunStatus::Stopped;
        run.jobs = vec![done_job(1, "a.txt"), done_job(2, "b.txt")];
        run.jobs[1].status = jynuu_protocol::StepStatus::Pending;
        run_state::save(&runs, &mut run).unwrap();

        let offer = get_run(state.clone(), &session.id).await;
        assert_eq!(offer["resumable"], true, "{offer}");
        assert_eq!(offer["run_id"], "run_stopped");
        assert_eq!(offer["done"], 1);
        assert_eq!(offer["total"], 2);
        assert_eq!(offer["message"], "append to both", "the request is what is continued");
        assert!(
            offer["goal"].as_str().unwrap_or_default().contains("review line"),
            "the goal names the work: {offer}"
        );

        // And a finished run is not offered, even though it has done jobs.
        run.status = RunStatus::Done;
        run_state::save(&runs, &mut run).unwrap();
        let after = get_run(state.clone(), &session.id).await;
        assert_eq!(after["resumable"], false, "a finished run has nothing to continue");

        drop(state);
        let _ = fs::remove_dir_all(&root);
    }

    // --- the thinking menu's contents ---------------------------------------

    /// A template that validates against three rungs above `off` can tell every
    /// level apart, so every level is offered.
    #[test]
    fn a_model_whose_template_names_three_rungs_is_offered_every_level() {
        let profile = jynuu_core::ModelProfile {
            honours_effort: true,
            honours_thinking_switch: true,
            accepted_efforts: vec!["low".into(), "medium".into(), "xhigh".into()],
            ..Default::default()
        };
        assert_eq!(levels_for(Some(&profile)), ReasoningEffort::all().to_vec());
    }

    /// The bug this exists for. Qwen4's template has `high`, not `medium`, so offering the app's own ladder sent a
    /// value the template raises on - a 500 on the first tool turn. The menu is
    /// now built from the model's tuple, and the middle row is still offered
    /// because it maps to `high`.
    #[test]
    fn a_qwen_template_is_offered_the_ladder_without_the_value_it_rejects() {
        let profile = jynuu_core::ModelProfile {
            honours_effort: true,
            honours_thinking_switch: true,
            accepted_efforts: vec!["off".into(), "low".into(), "high".into(), "xhigh".into()],
            ..Default::default()
        };
        assert_eq!(levels_for(Some(&profile)), ReasoningEffort::all().to_vec());
        // The row is offered, but what reaches the engine is the model's word.
        assert_eq!(
            profile.effort_for(ReasoningEffort::Medium).as_deref(),
            Some("high")
        );
    }

    /// A template that mentions `reasoning_effort` but validates it by some
    /// shape this app cannot read must not be offered levels that would be
    /// guessed at. `off` still works, because it is the switch and not an
    /// effort.
    #[test]
    fn a_template_with_no_readable_tuple_is_offered_only_off() {
        let profile = jynuu_core::ModelProfile {
            honours_effort: true,
            honours_thinking_switch: true,
            ..Default::default()
        };
        assert_eq!(levels_for(Some(&profile)), vec![ReasoningEffort::Off]);
    }

    /// `enable_thinking` is on or off and nothing in between, so offering four
    /// levels to a template that reads only that switch is offering three
    /// settings that cannot differ.
    #[test]
    fn a_model_with_only_the_on_off_switch_is_offered_two_levels() {
        let profile = jynuu_core::ModelProfile {
            honours_effort: false,
            honours_thinking_switch: true,
            ..Default::default()
        };
        assert_eq!(
            levels_for(Some(&profile)),
            vec![ReasoningEffort::Off, ReasoningEffort::Medium]
        );
    }

    /// No switch at all means no control. An empty list is how the UI is told
    /// to draw nothing, rather than a menu whose rows all do the same thing.
    #[test]
    fn a_model_with_no_switch_is_offered_nothing() {
        let profile = jynuu_core::ModelProfile::default();
        assert!(levels_for(Some(&profile)).is_empty());
    }

    /// Nothing loaded is not the same answer as nothing supported: the control
    /// must not blink away every time the engine restarts.
    #[test]
    fn an_unloaded_model_still_offers_the_ladder() {
        assert_eq!(levels_for(None), ReasoningEffort::all().to_vec());
    }

    /// The route used to answer `{"stopping": true}` and then keep serving, so
    /// the claim was untested and untrue. What is tested is the thing the UI
    /// depends on: the server is told to stop.
    #[tokio::test]
    async fn asking_to_shut_down_actually_signals_the_server_to_stop() {
        let base = tempfile::tempdir().unwrap();
        let state = state_with(&base.path().join("work"), &base.path().join("data"));

        // Nothing has asked yet, so a wait must not resolve.
        let pending = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            state.wait_for_shutdown(),
        )
        .await;
        assert!(pending.is_err(), "nothing asked, so nothing stops");

        let response = shutdown(State(state.clone())).await;
        assert_eq!(body(response).await["stopping"], json!(true));

        tokio::time::timeout(std::time::Duration::from_secs(5), state.wait_for_shutdown())
            .await
            .expect("the server was told to stop");
    }

    /// A waiter that subscribes *after* the request still sees it. This is the
    /// race that made a `Notify` the wrong tool.
    #[tokio::test]
    async fn a_late_waiter_still_sees_a_shutdown_that_already_happened() {
        let base = tempfile::tempdir().unwrap();
        let state = state_with(&base.path().join("work"), &base.path().join("data"));
        state.request_shutdown();
        tokio::time::timeout(std::time::Duration::from_secs(5), state.wait_for_shutdown())
            .await
            .expect("a request that arrived before the waiter is not lost");
    }

    #[test]
    fn the_model_picker_offers_only_files_the_gate_accepts() {        let base = tempfile::tempdir().unwrap();
        let models = base.path().join("models");
        fs::create_dir_all(&models).unwrap();
        fs::write(models.join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"), b"gguf").unwrap();
        fs::write(models.join("Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"), b"gguf").unwrap();
        fs::write(models.join("gemma4-12b-q4_k_m.gguf"), b"gguf").unwrap();
        let mut config = AppConfig::from_env();
        config.models_dir = models;
        config.model_path = None;

        let choices = model_choices(&config.models_dir, None);
        assert_eq!(
            choices.len(),
            1,
            "the two shards are one row, and a file this build refuses is not offered"
        );
        assert!(!choices.iter().any(|choice| choice.path.contains("gemma4")), "a file this build would refuse to load is not a choice");
        assert_eq!(choices[0].quant.as_deref(), Some("UD-Q4_K_M"), "the shipped packing");
        assert!(
            choices.iter().all(|choice| !choice.selected),
            "nothing is loaded, so no row claims to be running - a row that did \
             would be a row whose click is skipped"
        );
        assert_eq!(choices[0].model.as_deref(), Some("qwen4-35b-a3b"));
        assert!(!choices[0].downloadable, "both shards are on disk, so the row loads");

        let chosen = choices[0].path.clone();
        let choices = model_choices(&config.models_dir, Some(&chosen));
        assert!(choices[0].selected, "the loaded file is the selection");
    }

    /// After Unload - or before anything has loaded - every file on disk is a
    /// click that loads. The picker used to mark the *preferred* file as
    /// running in that state, and the UI skips a row that is already running,
    /// so the one click that could start the app answered with nothing.
    #[test]
    fn nothing_is_running_means_every_file_on_disk_can_be_loaded() {
        let base = tempfile::tempdir().unwrap();
        let models = base.path().join("models");
        fs::create_dir_all(&models).unwrap();
        fs::write(models.join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"), b"gguf").unwrap();
        fs::write(models.join("Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"), b"gguf").unwrap();
        let mut config = AppConfig::from_env();
        config.models_dir = models;
        config.model_path = None;

        let choices = model_choices(&config.models_dir, None);
        let on_disk: Vec<&ModelChoice> =
            choices.iter().filter(|choice| !choice.downloadable).collect();
        assert_eq!(on_disk.len(), 1, "two shards are one row");
        for choice in on_disk {
            assert!(
                !choice.selected,
                "{} is not running, so a click on it has to load it",
                choice.path
            );
        }

        // And the one that is running says so, so re-choosing it stays a no-op.
        let running = model_choices(&config.models_dir, Some(&choices[0].path));
        assert!(running[0].selected);
    }

    /// The back half of a split model is not a row: it cannot be loaded, and
    /// offering it would produce a choice that fails. A model with one shard
    /// missing is a download, not a load.
    #[test]
    fn a_split_model_is_one_row_and_a_half_downloaded_model_is_not_loadable() {
        let base = tempfile::tempdir().unwrap();
        let models = base.path().join("models");
        fs::create_dir_all(&models).unwrap();
        let entry = jynuu_core::catalog::entry_by_id("qwen4-35b-a3b").unwrap();
        let files = jynuu_core::catalog::entry_files(&models, entry);
        // The second shard only: the first is what the engine opens.
        fs::write(&files[1], b"gguf").unwrap();
        let mut config = AppConfig::from_env();
        config.models_dir = models.clone();
        config.model_path = None;

        let choices = model_choices(&config.models_dir, None);
        assert!(
            !choices.iter().any(|choice| choice.path.contains("00002-of-00002")),
            "a shard that is not the first is never offered: {:?}",
            choices.iter().map(|choice| &choice.path).collect::<Vec<_>>()
        );
        let qwen = choices
            .iter()
            .find(|choice| choice.model.as_deref() == Some("qwen4-35b-a3b"))
            .expect("the model the catalogue offers is still a row");
        assert!(
            qwen.downloadable,
            "one shard on disk is not a model, so the row downloads the rest"
        );
        assert!(!qwen.selected);

        // Both shards: the row becomes a file that can be loaded.
        fs::write(&files[0], b"gguf").unwrap();
        let choices = model_choices(&config.models_dir, None);
        let qwen = choices
            .iter()
            .find(|choice| choice.path == files[0].display().to_string())
            .expect("the first shard is the row");
        assert!(!qwen.downloadable);
        assert_eq!(qwen.name, entry.label);
    }

    #[test]
    fn a_model_loaded_outside_the_models_folder_still_appears() {
        let base = tempfile::tempdir().unwrap();
        let models = base.path().join("models");
        fs::create_dir_all(&models).unwrap();
        let elsewhere = base.path().join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        fs::write(&elsewhere, b"gguf").unwrap();
        let mut config = AppConfig::from_env();
        config.models_dir = models;
        config.model_path = None;

        let loaded = elsewhere.display().to_string();
        let choices = model_choices(&config.models_dir, Some(&loaded));
        let running = choices
            .iter()
            .find(|choice| choice.path == loaded)
            .expect("the running file is always offered");
        assert!(running.selected);
        assert!(
            choices.iter().any(|choice| choice.downloadable),
            "the missing catalogue file is still offered as a download"
        );
    }

    #[test]
    fn a_missing_catalogue_model_is_offered_as_a_download() {
        let base = tempfile::tempdir().unwrap();
        let models = base.path().join("models");
        fs::create_dir_all(&models).unwrap();
        let mut config = AppConfig::from_env();
        config.models_dir = models;
        config.model_path = None;

        let choices = model_choices(&config.models_dir, None);
        assert_eq!(
            choices.len(),
            jynuu_core::catalog::CATALOG.len(),
            "nothing on disk, so one row per model the catalogue offers"
        );
        assert!(choices.iter().all(|choice| choice.downloadable));
        assert!(
            choices.iter().all(|choice| !choice.selected),
            "a file that is not there is not the selection"
        );
        assert!(choices[0].path.ends_with(default_entry().files[0].filename));
        assert_eq!(choices[0].name, default_entry().label);
        assert_eq!(choices[0].quant.as_deref(), Some("UD-Q4_K_M"));
        assert_eq!(choices[0].model.as_deref(), Some("qwen4-35b-a3b"));
        assert!(
            choices[0].bytes.is_some_and(|bytes| bytes > 0),
            "a download states what it weighs before it starts"
        );
    }

    #[tokio::test]
    async fn the_file_tree_follows_the_workspace_a_person_chose() {
        let base = tempfile::tempdir().unwrap();
        let first = base.path().join("first");
        let second = base.path().join("second");
        let data = base.path().join("data");
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        fs::write(first.join("only-first.txt"), "first").unwrap();
        fs::write(second.join("only-second.txt"), "second").unwrap();
        let second_abs = display_path(&second.canonicalize().unwrap());
        let state = state_with(&first, &data);

        let view = body(
            workspace_info(State(state.clone()))
                .await
                .into_response(),
        )
        .await;
        assert_eq!(
            view["path"].as_str().unwrap(),
            display_path(&first.canonicalize().unwrap()),
            "the configured folder is the root before anyone chooses"
        );

        let response = set_workspace(
            State(state.clone()),
            Json(WorkspaceRequest {
                path: second.display().to_string(),
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK, "a folder can be chosen");
        let view = body(response).await;
        assert_eq!(view["name"], "second");
        assert_eq!(view["path"].as_str().unwrap(), second_abs);
        assert!(
            !view["path"].as_str().unwrap().starts_with(r"\\?\"),
            "the chosen folder is shown the way a person writes it"
        );

        let listing = body(
            list_files(
                State(state.clone()),
                Query(FileQuery { path: None }),
            )
            .await,
        )
        .await;
        let names: Vec<&str> = listing["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"only-second.txt"), "the tree moved with the root");
        assert!(!names.contains(&"only-first.txt"));

        let saved = fs::read_to_string(data.join("workspace.txt")).unwrap();
        assert_eq!(saved.trim(), second_abs);

        let recent = body(recent_workspaces(State(state.clone())).await.into_response()).await;
        assert_eq!(
            recent[0]["path"].as_str().unwrap(),
            second_abs,
            "the chosen folder leads the recent list"
        );
        assert_eq!(recent[0]["name"], "second");
        let saved_recent = fs::read_to_string(data.join("recent_workspaces.txt")).unwrap();
        assert!(
            saved_recent.lines().any(|line| line.trim() == second_abs),
            "the recent list survives a restart"
        );
    }

    /// A workspace reached through a symlink used to reject its own files: the
    /// handler compared a canonical target against a root it had not
    /// canonicalized, and the two never matched.
    #[tokio::test]
    async fn a_file_in_a_symlinked_workspace_is_served() {
        let base = tempfile::tempdir().unwrap();
        let real = base.path().join("real");
        let link = base.path().join("link");
        let data = base.path().join("data");
        fs::create_dir_all(&real).unwrap();
        fs::write(real.join("notes.md"), "text").unwrap();
        // Skip the test where the platform cannot make the link.
        #[cfg(windows)]
        let made = std::os::windows::fs::symlink_dir(&real, &link).is_ok();
        #[cfg(not(windows))]
        let made = std::os::unix::fs::symlink(&real, &link).is_ok();
        if !made {
            return;
        }

        let state = state_with(&link, &data);
        let response = raw_file(
            State(state.clone()),
            Query(FileQuery {
                path: Some("notes.md".to_string()),
            }),
        )
        .await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "a workspace behind a symlink serves its own files"
        );
    }

    /// And the escape is still refused through the same resolver the tools use.
    #[tokio::test]
    async fn raw_file_refuses_a_path_outside_the_workspace() {
        let base = tempfile::tempdir().unwrap();
        let work = base.path().join("work");
        let data = base.path().join("data");
        fs::create_dir_all(&work).unwrap();
        fs::write(base.path().join("outside.md"), "secret").unwrap();
        let state = state_with(&work, &data);

        let response = raw_file(
            State(state.clone()),
            Query(FileQuery {
                path: Some("../outside.md".to_string()),
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn a_file_cannot_become_the_workspace() {
        let base = tempfile::tempdir().unwrap();
        let work = base.path().join("work");
        let data = base.path().join("data");
        fs::create_dir_all(&work).unwrap();
        let note = work.join("notes.md");
        fs::write(&note, "text").unwrap();
        let state = state_with(&work, &data);

        let response = set_workspace(
            State(state.clone()),
            Json(WorkspaceRequest {
                path: note.display().to_string(),
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            state.workspace().await,
            work,
            "a refused choice leaves the root alone"
        );
        assert!(!data.join("workspace.txt").exists());
    }

    #[tokio::test]
    async fn a_folder_dialog_is_refused_in_headless_tests() {
        let base = tempfile::tempdir().unwrap();
        let work = base.path().join("work");
        fs::create_dir_all(&work).unwrap();
        let state = state_with(&work, &base.path().join("data"));

        let response = pick_workspace(State(state.clone())).await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "the test suite has no desktop to draw an operating system dialog on"
        );
        assert!(
            !state.picking_folder.load(Ordering::SeqCst),
            "the picker guard is not left on after a refusal"
        );
    }

    /// Choosing a models folder swaps the live folder, remembers it for the
    /// next launch, and makes its files the picker's rows - the point being a
    /// folder on another drive when the system drive is full.
    #[tokio::test]
    async fn a_chosen_models_folder_is_live_listed_and_remembered() {
        let base = tempfile::tempdir().unwrap();
        let first = base.path().join("models-a");
        let second = base.path().join("models-b");
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        let entry = jynuu_core::catalog::entry_by_id("qwen4-35b-a3b").unwrap();
        for file in jynuu_core::catalog::entry_files(&second, entry) {
            fs::write(&file, b"gguf").unwrap();
        }
        let mut config = AppConfig::from_env();
        config.workspace = base.path().join("work");
        config.data_dir = base.path().join("data");
        config.models_dir = first.clone();
        config.model_path = None;
        config.mock_model = true;
        let state = crate::create_app(config);

        let before = models_folder(State(state.clone())).await.0;
        assert_eq!(before.path, display_path(&first));
        assert!(model_choices(&state.models_dir().await, None)
            .iter()
            .any(|choice| choice.downloadable));

        let response = set_models_folder(
            State(state.clone()),
            Json(ModelsFolderRequest { path: second.display().to_string() }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK, "a folder can be chosen");
        let view = body(response).await;
        let canonical = second.canonicalize().unwrap();
        assert_eq!(view["name"], "models-b");
        assert_eq!(view["path"].as_str().unwrap(), display_path(&canonical));
        // The live folder is the readable form, not the verbatim path
        // `canonicalize` returns on Windows: rows built from it go to
        // llama.cpp, which cannot open `\\?\C:/...`.
        let readable = jynuu_core::config::plain_path(&canonical);
        assert_eq!(state.models_dir().await, readable, "the live folder moved");

        let choices = model_choices(&state.models_dir().await, None);
        let qwen = choices
            .iter()
            .find(|choice| choice.model.as_deref() == Some("qwen4-35b-a3b"))
            .expect("the model in the chosen folder is a row");
        assert!(!qwen.downloadable, "the model in the chosen folder is on disk");
        assert!(
            PathBuf::from(&qwen.path).starts_with(&readable),
            "the row comes from the chosen folder: {}",
            qwen.path
        );
        assert!(
            !qwen.path.starts_with(r"\\?\"),
            "a row's path is one the engine can open: {}",
            qwen.path
        );

        let saved = fs::read_to_string(base.path().join("data").join("models_dir.txt")).unwrap();
        assert_eq!(saved.trim(), display_path(&canonical), "remembered for the next launch");
        let _ = fs::remove_dir_all(base.path());
    }

    #[tokio::test]
    async fn a_bad_models_folder_is_refused_and_a_running_download_pins_the_folder() {
        let base = tempfile::tempdir().unwrap();
        let models = base.path().join("models");
        fs::create_dir_all(&models).unwrap();
        let file = base.path().join("not-a-folder.txt");
        fs::write(&file, b"x").unwrap();
        let mut config = AppConfig::from_env();
        config.workspace = base.path().join("work");
        config.data_dir = base.path().join("data");
        config.models_dir = models.clone();
        config.model_path = None;
        config.mock_model = true;
        let state = crate::create_app(config);

        let relative = set_models_folder(
            State(state.clone()),
            Json(ModelsFolderRequest { path: "relative/models".into() }),
        )
        .await;
        assert_eq!(relative.status(), StatusCode::BAD_REQUEST);
        let missing = set_models_folder(
            State(state.clone()),
            Json(ModelsFolderRequest { path: base.path().join("missing").display().to_string() }),
        )
        .await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        let not_a_folder = set_models_folder(
            State(state.clone()),
            Json(ModelsFolderRequest { path: file.display().to_string() }),
        )
        .await;
        assert_eq!(not_a_folder.status(), StatusCode::BAD_REQUEST);
        assert_eq!(state.models_dir().await, models, "a refused choice leaves the folder alone");

        state.download.lock().await.downloading = true;
        let pinned = set_models_folder(
            State(state.clone()),
            Json(ModelsFolderRequest { path: models.display().to_string() }),
        )
        .await;
        assert_eq!(pinned.status(), StatusCode::CONFLICT, "a download pins its folder");
        state.download.lock().await.downloading = false;

        let response = pick_models_folder(State(state.clone()), None).await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "the test suite has no desktop to draw an operating system dialog on"
        );
        assert!(!state.picking_folder.load(Ordering::SeqCst));
        let _ = fs::remove_dir_all(base.path());
    }

    /// Mock mode has no engine to load a model into. A click on a real row
    /// used to answer with the mock status, which made the selection look
    /// like it did nothing; the refusal says what happened instead.
    #[tokio::test]
    async fn loading_a_real_model_in_mock_mode_says_why_it_cannot() {
        let base = tempfile::tempdir().unwrap();
        let work = base.path().join("work");
        fs::create_dir_all(&work).unwrap();
        let state = state_with(&work, &base.path().join("data"));

        let response = model_load(
            State(state),
            Json(LoadRequest { path: Some("F:\\models\\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".into()) }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let answer = body(response).await;
        assert!(
            answer["error"].as_str().is_some_and(|error| error.contains("mock mode")),
            "the refusal names mock mode: {answer}"
        );
        let _ = fs::remove_dir_all(base.path());
    }
}
