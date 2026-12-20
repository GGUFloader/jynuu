//! A model's download: one transfer per file, resumable, visible on the socket.
//!
//! A 10 GB body cannot be one request the UI waits on, so the transfer runs as
//! a task and says where it is over the WebSocket. It writes to a `.part` file
//! and renames it into place only when the whole body arrived: this build's
//! load gate reads the file's *name*, so a truncated `*.gguf` would look
//! loadable and fail after the engine had already started.
//!
//! A model is a set of files, not one. The 35B Qwen is published split across
//! two shards, and a model is only present when every shard is - so the
//! progress numbers here are the whole model's, and a file that is already on
//! disk is counted rather than fetched again.

use crate::state::AppState;
use jynuu_core::catalog::{entry_by_id, entry_bytes, entry_files, entry_present, CatalogEntry};
use jynuu_protocol::ServerEvent;
use futures_util::StreamExt;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio_util::sync::CancellationToken;

/// How often a running transfer says where it is: far enough apart that the
/// socket is not one event per chunk, close enough that the number moves.
const PROGRESS_BYTES: u64 = 16 * 1024 * 1024;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(400);

/// The error a cancelled transfer returns. It is not shown as a failure: the
/// task reports the `cancelled` state instead, with the bytes kept on disk.
const CANCELLED: &str = "download cancelled";

/// The download's state, as `GET /api/model/download` reports it and as the
/// socket carries it.
#[derive(Clone, Debug, Default, Serialize)]
pub struct DownloadProgress {
    /// "" before anything ran, then "started", "progress", "done", "error" or
    /// "cancelled". A cancelled download keeps its `.part` file and resumes on
    /// the next start.
    pub state: String,
    pub downloading: bool,
    /// Bytes of the *whole model* on disk, shards already finished included.
    pub downloaded: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// The catalogue id being fetched, so a second window can say which model
    /// the bar belongs to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The file being written right now.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
}

/// The file a model is loaded through: its first shard, inside the live
/// models folder (the default under `%APPDATA%` or the one chosen in the
/// model menu).
pub fn target_path_for(models_dir: &Path, entry: &CatalogEntry) -> PathBuf {
    models_dir.join(entry.files[0].filename)
}

/// The partial file a transfer writes. It sits beside the target so the rename
/// that finishes the download stays on one filesystem.
fn part_path(target: &Path) -> PathBuf {
    let mut name = target.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    target.with_file_name(name)
}

/// Where a transfer starts, given what the part file already holds and what the
/// host answered. Only a 206 continues a part: a 200 is the whole body, and
/// appending it to what is already on disk would produce a file that is large,
/// named like a model, and not one.
fn resume_plan(part_len: u64, status: reqwest::StatusCode) -> (bool, u64) {
    if status == reqwest::StatusCode::PARTIAL_CONTENT && part_len > 0 {
        (true, part_len)
    } else {
        (false, 0)
    }
}

/// Start the download of a model. One at a time: a second click is refused
/// rather than writing the same file twice.
///
/// The "already downloaded" check happens *before* the flag is set. It used to
/// come after, so the early return left `downloading: true` with nothing
/// running, and every later attempt was refused with "already running" until
/// the process was restarted.
pub async fn start(state: Arc<AppState>, model: Option<String>) -> Result<(), String> {
    let entry = match model.as_deref() {
        None | Some("") => jynuu_core::catalog::default_entry(),
        Some(id) => {
            entry_by_id(id).ok_or_else(|| format!("{id} is not a model this build offers"))?
        }
    };
    let models_dir = jynuu_core::config::plain_path(&state.models_dir().await);
    if entry_present(&models_dir, entry) {
        return Err(format!("{} is already downloaded", entry.label));
    }
    {
        let mut progress = state.download.lock().await;
        if progress.downloading {
            return Err("a model download is already running".to_string());
        }
        progress.state = "started".to_string();
        progress.downloading = true;
        progress.downloaded = 0;
        progress.total = Some(entry_bytes(entry));
        progress.message = None;
        progress.model = Some(entry.id.to_string());
        progress.file = None;
    }
    crate::routes::announce(
        &state,
        ServerEvent::ModelDownload {
            state: "started".to_string(),
            downloaded: 0,
            total: Some(entry_bytes(entry)),
            message: None,
            model: Some(entry.id.to_string()),
            file: None,
        },
    );
    let cancel = CancellationToken::new();
    *state
        .download_cancel
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(cancel.clone());
    tokio::spawn(async move { run(state, entry, cancel, models_dir).await });
    Ok(())
}

/// Stop the running download. The task notices at the next chunk or stalled
/// read, flushes what arrived into the `.part` file, and reports `cancelled`;
/// a later start of the same model sends a Range request from that offset.
pub async fn cancel(state: &AppState) -> Result<(), String> {
    if !state.download.lock().await.downloading {
        return Err("no model download is running".to_string());
    }
    let token = state
        .download_cancel
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    match token {
        Some(token) => {
            token.cancel();
            Ok(())
        }
        None => Err("no model download is running".to_string()),
    }
}

async fn run(
    state: Arc<AppState>,
    entry: &'static CatalogEntry,
    cancel: CancellationToken,
    models_dir: PathBuf,
) {
    // A panic inside `transfer` would unwind past `report` and leave
    // `downloading: true` with nothing running - the same stuck state the
    // early return used to cause. This clears the flag on the way out however
    // the task ends. `report` has already set the final state in the normal
    // cases, so this only ever fires on an unwind.
    struct ClearOnDrop(Arc<AppState>);
    impl Drop for ClearOnDrop {
        fn drop(&mut self) {
            if let Ok(mut progress) = self.0.download.try_lock() {
                progress.downloading = false;
            }
        }
    }
    let _clear = ClearOnDrop(state.clone());

    let outcome = fetch_entry(&state, entry, &cancel, &models_dir).await;
    // Clear the token before the final report: until the report sets
    // `downloading` false, no new transfer can start, so this cannot remove a
    // later transfer's signal.
    *state
        .download_cancel
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    match outcome {
        Ok((downloaded, total)) => {
            report(&state, "done", downloaded, total, None, entry, None).await;
        }
        Err(_error) if cancel.is_cancelled() => {
            // The bytes already on disk stay, so the next attempt resumes
            // instead of starting a 35 GB transfer over.
            let (downloaded, total) = {
                let progress = state.download.lock().await;
                (progress.downloaded, progress.total)
            };
            report(&state, "cancelled", downloaded, total, None, entry, None).await;
        }
        Err(error) => {
            // The bytes already on disk stay, so the next attempt resumes
            // instead of starting a 35 GB transfer over.
            let downloaded = state.download.lock().await.downloaded;
            report(&state, "error", downloaded, None, Some(error), entry, None).await;
        }
    }
}

/// Fetch every file of a model that is not on disk yet, one after the other.
///
/// Sequential on purpose: two 20 GB transfers at once on a machine that is
/// about to load the result is how a download turns into a swap file.
async fn fetch_entry(
    state: &AppState,
    entry: &'static CatalogEntry,
    cancel: &CancellationToken,
    models_dir: &Path,
) -> Result<(u64, Option<u64>), String> {
    let total = entry_bytes(entry);
    let mut done = 0u64;
    for target in entry_files(models_dir, entry) {
        if cancel.is_cancelled() {
            return Err(CANCELLED.to_string());
        }
        let name = target
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        if let Ok(meta) = tokio::fs::metadata(&target).await {
            // A shard that is already in place is counted, not fetched again:
            // a resumed download of a split model must not restart from zero.
            done += meta.len();
            continue;
        }
        let url = entry
            .files
            .iter()
            .find(|file| file.filename == name)
            .map(|file| file.url)
            .ok_or_else(|| format!("{name} has no download address"))?;
        report(
            state,
            "progress",
            done,
            Some(total),
            None,
            entry,
            Some(name.clone()),
        )
        .await;
        let (downloaded, _) =
            transfer_file(state, &target, url, done, Some(total), entry, cancel).await?;
        done = downloaded;
    }
    Ok((done, Some(total)))
}

/// One file, as the tests drive it: no model around it and no offset.
#[cfg(test)]
async fn transfer(
    state: &AppState,
    target: &Path,
    url: &str,
) -> Result<(u64, Option<u64>), String> {
    transfer_file(
        state,
        target,
        url,
        0,
        None,
        jynuu_core::catalog::default_entry(),
        &CancellationToken::new(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn transfer_file(
    state: &AppState,
    target: &Path,
    url: &str,
    offset: u64,
    total: Option<u64>,
    entry: &CatalogEntry,
    cancel: &CancellationToken,
) -> Result<(u64, Option<u64>), String> {
    let name = target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned());
    let part = part_path(target);
    if let Some(parent) = target.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|error| format!("the models folder could not be created: {error}"))?;
    }
    let part_len = tokio::fs::metadata(&part)
        .await
        .map(|meta| meta.len())
        .unwrap_or(0);
    if cancel.is_cancelled() {
        return Err(CANCELLED.to_string());
    }
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .build()
        .map_err(|error| error.to_string())?;
    let mut request = client.get(url);
    if part_len > 0 {
        request = request.header(reqwest::header::RANGE, format!("bytes={part_len}-"));
    }
    let response = tokio::select! {
        _ = cancel.cancelled() => return Err(CANCELLED.to_string()),
        response = request.send() => response
            .map_err(|error| format!("the download could not start: {error}"))?,
    };
    if !response.status().is_success() {
        return Err(format!(
            "the model host answered {}",
            response.status().as_u16()
        ));
    }
    let (resuming, start) = resume_plan(part_len, response.status());
    let length = response.content_length().unwrap_or(0);
    // This file's own length is what the body is checked against; the number
    // the UI sees is the whole model's.
    let file_total = (length > 0).then(|| start + length);
    let shown_total = total.or(file_total);

    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(resuming)
        .truncate(!resuming)
        .open(&part)
        .await
        .map_err(|error| format!("{} could not be opened: {error}", part.display()))?;

    let mut downloaded = start;
    let mut reported_bytes = downloaded;
    let mut reported_at = Instant::now();
    let mut stream = response.bytes_stream();
    loop {
        let next = tokio::select! {
            _ = cancel.cancelled() => {
                // Keep what arrived: flush the part, record where it stopped,
                // and let `run` report `cancelled`. The next start resumes from
                // this file's length.
                let _ = file.flush().await;
                drop(file);
                report(
                    state,
                    "progress",
                    offset + downloaded,
                    shown_total,
                    None,
                    entry,
                    name.clone(),
                )
                .await;
                return Err(CANCELLED.to_string());
            }
            next = stream.next() => next,
        };
        let Some(chunk) = next else { break };
        let chunk = chunk.map_err(|error| format!("the download stopped: {error}"))?;
        file.write_all(&chunk)
            .await
            .map_err(|error| format!("the model could not be written: {error}"))?;
        downloaded += chunk.len() as u64;
        if downloaded - reported_bytes >= PROGRESS_BYTES
            || reported_at.elapsed() >= PROGRESS_INTERVAL
        {
            reported_bytes = downloaded;
            reported_at = Instant::now();
            report(
                state,
                "progress",
                offset + downloaded,
                shown_total,
                None,
                entry,
                name.clone(),
            )
            .await;
        }
    }
    file.flush()
        .await
        .map_err(|error| format!("the model could not be flushed: {error}"))?;
    drop(file);

    if let Some(file_total) = file_total {
        if downloaded != file_total {
            return Err(format!(
                "the transfer ended at {downloaded} of {file_total} bytes; it will resume next time"
            ));
        }
    }
    tokio::fs::rename(&part, target)
        .await
        .map_err(|error| format!("the model could not be moved into place: {error}"))?;
    Ok((offset + downloaded, shown_total))
}

/// Record where the transfer is, then say it once. The state file and the
/// event are written from one place so a window that reloads mid-download reads
/// what the last event said.
async fn report(
    state: &AppState,
    phase: &str,
    downloaded: u64,
    total: Option<u64>,
    message: Option<String>,
    entry: &CatalogEntry,
    file: Option<String>,
) {
    {
        let mut progress = state.download.lock().await;
        *progress = DownloadProgress {
            state: phase.to_string(),
            downloading: matches!(phase, "started" | "progress"),
            downloaded,
            total,
            message: message.clone(),
            model: Some(entry.id.to_string()),
            file: file.clone(),
        };
    }
    crate::routes::announce(
        state,
        ServerEvent::ModelDownload {
            state: phase.to_string(),
            downloaded,
            total,
            message,
            model: Some(entry.id.to_string()),
            file,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::config::AppConfig;

    fn app() -> Arc<AppState> {
        let root = std::env::temp_dir().join(format!("jynuu-dl-{}", uuid::Uuid::new_v4()));
        let mut config = AppConfig::from_env();
        config.data_dir = root.clone();
        config.workspace = root.join("work");
        config.models_dir = root.join("models");
        config.model_path = None;
        crate::create_app(config)
    }

    fn target_path(state: &AppState) -> PathBuf {
        target_path_for(&state.config.models_dir, jynuu_core::catalog::default_entry())
    }

    #[test]
    fn a_host_that_ignores_the_range_restarts_the_part() {
        assert_eq!(resume_plan(500, reqwest::StatusCode::PARTIAL_CONTENT), (true, 500));
        assert_eq!(
            resume_plan(500, reqwest::StatusCode::OK),
            (false, 0),
            "a whole body is never appended to a part"
        );
        assert_eq!(
            resume_plan(0, reqwest::StatusCode::PARTIAL_CONTENT),
            (false, 0),
            "nothing to resume from"
        );
    }

    #[test]
    fn the_part_sits_next_to_the_catalogue_file() {
        let state = app();
        let target = target_path(&state);
        assert_eq!(target.parent(), Some(state.config.models_dir.as_path()));
        let first = jynuu_core::catalog::default_entry().files[0].filename;
        assert!(target.ends_with(first));
        assert_eq!(
            part_path(&target),
            target.with_file_name(format!("{first}.part")),
            "the partial file is not named like a model"
        );
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    #[tokio::test]
    async fn a_second_download_is_refused_while_one_is_running() {
        let state = app();
        state.download.lock().await.downloading = true;
        let error = start(state.clone(), None).await.unwrap_err();
        assert!(error.contains("already running"), "{error}");
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// A model this build does not offer is refused before anything is
    /// written, rather than downloading whatever a typo points at.
    #[tokio::test]
    async fn an_unknown_model_is_refused() {
        let state = app();
        let error = start(state.clone(), Some("gemma4-12b".to_string()))
            .await
            .unwrap_err();
        assert!(error.contains("not a model this build offers"), "{error}");
        assert!(!state.download.lock().await.downloading);
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// A split model with both shards on disk is downloaded, not fetched again.
    #[tokio::test]
    async fn a_whole_model_is_already_downloaded() {
        let state = app();
        let entry = entry_by_id("qwen4-35b-a3b").unwrap();
        std::fs::create_dir_all(&state.config.models_dir).unwrap();
        for file in entry_files(&state.config.models_dir, entry) {
            std::fs::write(&file, b"gguf").unwrap();
        }
        let error = start(state.clone(), Some(entry.id.to_string()))
            .await
            .unwrap_err();
        assert!(error.contains("already downloaded"), "{error}");
        assert!(!state.download.lock().await.downloading);
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// The regression: the file-exists check used to run *after* the flag was
    /// set, so the early return left `downloading: true` with nothing running
    /// and every later attempt was refused until the process restarted.
    #[tokio::test]
    async fn a_refused_download_does_not_leave_the_flag_stuck() {
        let state = app();
        // The default model is split: both shards on disk is "already
        // downloaded". One shard alone is a resumable download, not a refusal.
        let entry = jynuu_core::catalog::default_entry();
        std::fs::create_dir_all(&state.config.models_dir).unwrap();
        for file in entry_files(&state.config.models_dir, entry) {
            std::fs::write(&file, b"already here").unwrap();
        }

        let error = start(state.clone(), None).await.unwrap_err();
        assert!(error.contains("already downloaded"), "{error}");

        let progress = state.download.lock().await.clone();
        assert!(
            !progress.downloading,
            "a download that never started must not report one running"
        );
        assert_eq!(progress.state, "", "and must not claim it started");

        // And the flag is still clear, so a real transfer is not blocked.
        assert!(
            !state.download.lock().await.downloading,
            "a later download is not refused with 'already running'"
        );
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// A refused start must not have announced anything either: the header
    /// would otherwise show a transfer that does not exist.
    #[tokio::test]
    async fn a_refused_download_reports_no_progress() {
        let state = app();
        let entry = jynuu_core::catalog::default_entry();
        std::fs::create_dir_all(&state.config.models_dir).unwrap();
        for file in entry_files(&state.config.models_dir, entry) {
            std::fs::write(&file, b"already here").unwrap();
        }

        let _ = start(state.clone(), None).await.unwrap_err();
        let progress = state.download.lock().await.clone();
        assert_eq!(progress.downloaded, 0);
        assert_eq!(progress.total, None);
        assert!(progress.message.is_none());
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    // --- end to end, against a loopback host -------------------------------
    //
    // The 10 GB transfer against the real host has never been run, so the
    // parts that only show up with a real socket - a 206 continuing a part, a
    // 200 restarting it, the rename only when the body is whole - were
    // asserted on pure helpers and nothing else. These drive the real
    // `transfer` over HTTP on 127.0.0.1 with a small body, which is the same
    // code path with a different URL and a file that fits on disk.

    /// How the loopback host behaves, so the cases that only appear against a
    /// real socket can be produced deliberately.
    #[derive(Clone, Copy)]
    struct Host {
        /// Answer 206 for a `Range` request. When false the host ignores the
        /// range and sends the whole body with a 200, which is what a server
        /// without range support does.
        honour_range: bool,
        /// Claim a `Content-Length` larger than the bytes actually sent, which
        /// is how a transfer ends short.
        overstate: Option<usize>,
    }

    impl Default for Host {
        fn default() -> Self {
            Self { honour_range: true, overstate: None }
        }
    }

    /// Serve `body` on a free loopback port. Returns the URL. The server ends
    /// when the listener is dropped at the end of the test.
    async fn serve(body: Vec<u8>, host: Host) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let body = body.clone();
                tokio::spawn(async move {
                    let mut buffer = vec![0u8; 4096];
                    let Ok(read) = stream.read(&mut buffer).await else { return };
                    let request = String::from_utf8_lossy(&buffer[..read]).to_string();
                    // `bytes=N-` means continue from N.
                    let asked = request
                        .lines()
                        .find(|line| line.to_ascii_lowercase().starts_with("range:"))
                        .and_then(|line| line.split('=').nth(1))
                        .and_then(|spec| spec.split('-').next())
                        .and_then(|n| n.trim().parse::<usize>().ok())
                        .unwrap_or(0)
                        .min(body.len());
                    let start = if host.honour_range { asked } else { 0 };
                    let slice = &body[start..];
                    let status = if start > 0 { "206 Partial Content" } else { "200 OK" };
                    let claimed = host.overstate.unwrap_or(slice.len());
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {claimed}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                    );
                    let _ = stream.write_all(head.as_bytes()).await;
                    let _ = stream.write_all(slice).await;
                    let _ = stream.flush().await;
                });
            }
        });
        format!("http://127.0.0.1:{port}/model.gguf")
    }

    #[tokio::test]
    async fn a_whole_body_is_written_and_renamed_into_place() {
        let state = app();
        let body = b"a complete model body".to_vec();
        let url = serve(body.clone(), Host::default()).await;
        let target = target_path(&state);

        let (downloaded, total) = transfer(&state, &target, &url).await.unwrap();
        assert_eq!(downloaded, body.len() as u64);
        assert_eq!(total, Some(body.len() as u64));
        assert_eq!(std::fs::read(&target).unwrap(), body, "the body arrived whole");
        assert!(
            !part_path(&target).exists(),
            "the part is gone once the file is in place"
        );
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// The load gate reads the file's *name*, so a body that ends short must
    /// never be renamed to `.gguf`. It stays a `.part` for the next attempt.
    #[tokio::test]
    async fn a_truncated_body_is_not_renamed_into_place() {
        let state = app();
        let body = b"only these bytes".to_vec();
        // The host claims 100 bytes and sends 16.
        let url = serve(body.clone(), Host { overstate: Some(100), ..Host::default() }).await;
        let target = target_path(&state);

        let error = transfer(&state, &target, &url).await.unwrap_err();
        // Either layer may catch it: reqwest notices the body ended short, and
        // the length check in `transfer` is the second line. What matters is
        // that it is an error and nothing was renamed.
        assert!(!error.is_empty(), "a short body is an error");
        assert!(
            !target.exists(),
            "a truncated file is never named like a model"
        );
        assert_eq!(
            std::fs::read(part_path(&target)).unwrap(),
            body,
            "the bytes that did arrive are kept"
        );
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// A host that answers 206 continues the part instead of starting over.
    #[tokio::test]
    async fn a_206_continues_the_part_and_the_result_is_one_file() {
        let state = app();
        let body = b"0123456789".to_vec();
        let url = serve(body.clone(), Host::default()).await;
        let target = target_path(&state);
        std::fs::create_dir_all(&state.config.models_dir).unwrap();
        // The first four bytes are already on disk.
        std::fs::write(part_path(&target), &body[..4]).unwrap();

        let (downloaded, total) = transfer(&state, &target, &url).await.unwrap();
        assert_eq!(downloaded, body.len() as u64, "resumed, not restarted");
        assert_eq!(total, Some(body.len() as u64));
        assert_eq!(
            std::fs::read(&target).unwrap(),
            body,
            "the resumed file is the whole body, not a doubled one"
        );
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// A host that ignores the range answers 200 with the whole body. Appending
    /// that to the part would produce a file that is large, named like a model,
    /// and not one.
    #[tokio::test]
    async fn a_200_after_a_part_restarts_instead_of_appending() {
        let state = app();
        let body = b"fresh body".to_vec();
        let url = serve(body.clone(), Host { honour_range: false, ..Host::default() }).await;
        let target = target_path(&state);
        std::fs::create_dir_all(&state.config.models_dir).unwrap();
        std::fs::write(part_path(&target), b"stale bytes that must go").unwrap();

        let (downloaded, _) = transfer(&state, &target, &url).await.unwrap();
        assert_eq!(downloaded, body.len() as u64, "counted from zero, not the part");
        assert_eq!(
            std::fs::read(&target).unwrap(),
            body,
            "the stale part was truncated, not prepended"
        );
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// A host that cannot be reached is an error the state reports, and the
    /// bytes already on disk stay so the next attempt resumes.
    #[tokio::test]
    async fn an_unreachable_host_is_an_error_and_keeps_the_part() {
        let state = app();
        let target = target_path(&state);
        std::fs::create_dir_all(&state.config.models_dir).unwrap();
        std::fs::write(part_path(&target), b"kept").unwrap();

        // Port 1 on loopback refuses.
        let error = transfer(&state, &target, "http://127.0.0.1:1/model.gguf")
            .await
            .unwrap_err();
        assert!(error.contains("could not start"), "{error}");
        assert_eq!(
            std::fs::read(part_path(&target)).unwrap(),
            b"kept",
            "a failed attempt resumes next time"
        );
        assert!(!target.exists(), "and nothing was renamed into place");
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// A non-success status is an error rather than a body.
    #[tokio::test]
    async fn a_refused_request_is_an_error() {
        let state = app();
        let target = target_path(&state);
        let error = transfer(&state, &target, "http://127.0.0.1:1/x.gguf")
            .await
            .unwrap_err();
        assert!(!error.is_empty());
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// The offset is what makes a split model's progress the whole model's:
    /// the second shard starts from what the first one weighed, so the bar
    /// does not jump back to zero halfway through.
    #[tokio::test]
    async fn a_shard_after_the_first_counts_from_what_is_already_on_disk() {
        let state = app();
        let body = b"second shard".to_vec();
        let url = serve(body.clone(), Host::default()).await;
        let target = state.config.models_dir.join("second.gguf");
        let first_shard = 1_000u64;

        let (downloaded, total) = transfer_file(
            &state,
            &target,
            &url,
            first_shard,
            Some(first_shard + body.len() as u64),
            jynuu_core::catalog::default_entry(),
            &CancellationToken::new(),
        )
        .await
        .unwrap();

        assert_eq!(
            downloaded,
            first_shard + body.len() as u64,
            "the number a window shows is the whole model"
        );
        assert_eq!(total, Some(first_shard + body.len() as u64));
        assert_eq!(std::fs::read(&target).unwrap(), body);
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// Cancelling with nothing running is refused rather than pretending it
    /// stopped something.
    #[tokio::test]
    async fn cancelling_when_nothing_is_running_is_refused() {
        let state = app();
        let error = cancel(&state).await.unwrap_err();
        assert!(error.contains("no model download"), "{error}");
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// Cancel trips the running transfer's token, which is what makes the
    /// transfer loop stop and keep its part file.
    #[tokio::test]
    async fn cancel_signals_the_running_transfer() {
        let state = app();
        {
            let mut progress = state.download.lock().await;
            progress.state = "progress".to_string();
            progress.downloading = true;
        }
        let token = CancellationToken::new();
        *state
            .download_cancel
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(token.clone());
        cancel(&state).await.unwrap();
        assert!(token.is_cancelled(), "the transfer is told to stop");
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// A transfer told to stop before it starts writes nothing and reports the
    /// cancellation error, which `run` turns into the `cancelled` state.
    #[tokio::test]
    async fn a_cancelled_transfer_writes_nothing() {
        let state = app();
        let body = b"never fetched".to_vec();
        let url = serve(body, Host::default()).await;
        let target = target_path(&state);
        let token = CancellationToken::new();
        token.cancel();

        let error = transfer_file(
            &state,
            &target,
            &url,
            0,
            None,
            jynuu_core::catalog::default_entry(),
            &token,
        )
        .await
        .unwrap_err();
        assert_eq!(error, CANCELLED);
        assert!(!target.exists(), "nothing was renamed into place");
        assert!(!part_path(&target).exists(), "nothing was written");
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// A shard that is already in place is counted, not fetched again: a
    /// resumed download of a split model must not restart the first 23 GB.
    #[tokio::test]
    async fn a_shard_already_on_disk_is_counted_and_not_fetched_again() {
        let state = app();
        std::fs::create_dir_all(&state.config.models_dir).unwrap();
        // A model whose URLs cannot be reached, with its first file present.
        let entry = jynuu_core::catalog::CatalogEntry {
            id: "test-split",
            label: "Test split",
            tagline: "two files",
            arch: "test",
            size: "1B",
            family: &["test-split"],
            quants: &["Q4"],
            default_quant: "Q4",
            files: &[
                jynuu_core::catalog::ModelFile {
                    filename: "first.gguf",
                    url: "http://127.0.0.1:1/first.gguf",
                    bytes: 4,
                },
                jynuu_core::catalog::ModelFile {
                    filename: "second.gguf",
                    url: "http://127.0.0.1:1/second.gguf",
                    bytes: 6,
                },
            ],
            known_switches: None,
            known_efforts: None,
        };
        let files = entry_files(&state.config.models_dir, &entry);
        std::fs::write(&files[0], b"done").unwrap();

        // The first shard is skipped, so the only failure is the second shard's
        // unreachable host - and the count already includes the first.
        let error = fetch_entry(
            &state,
            Box::leak(Box::new(entry)),
            &CancellationToken::new(),
            &state.config.models_dir,
        )
        .await
        .unwrap_err();
        assert!(error.contains("could not start"), "{error}");
        assert_eq!(
            state.download.lock().await.downloaded,
            4,
            "what is already on disk is part of the progress"
        );
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }
}
