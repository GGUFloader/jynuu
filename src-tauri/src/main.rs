//! The desktop shell.
//!
//! The window is a thin frame over the in-process backend: the shell starts the
//! axum server on a free port, waits for it to answer, then navigates the
//! webview to it. One origin means the UI's `fetch` and `WebSocket` calls need
//! no IPC bridge and no second contract to keep in sync.

// A release build is a GUI app, not a console app. Without this the installed
// window opens with a black console behind it showing the backend's log lines.
// Debug builds keep the console so `cargo run` still prints tracing output.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::Arc;
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    // Closing the window has to unload the engine explicitly: it is a child
    // process, neither Windows nor Unix ends children with their parent, and
    // the destructors never run on the way out. Without this a whole model
    // stays resident after the app is gone and the next launch adds a second
    // copy.
    let shutdown: Arc<std::sync::Mutex<Option<Arc<jynuu_api::AppState>>>> =
        Arc::new(std::sync::Mutex::new(None));
    let slot = shutdown.clone();

    let app = tauri::Builder::default()
        .setup(move |app| {
            let mut config = jynuu_core::config::AppConfig::from_env();
            // Port 0 lets the OS pick; the URL is passed to the window below.
            config.port = 0;
            // A checkout serves the UI from cwd/ui/dist; an installed bundle
            // carries it as a resource, which `from_env` does not know about.
            // JYNUU_UI_DIST stays the explicit override and is never second-
            // guessed here.
            if std::env::var_os("JYNUU_UI_DIST").is_none() {
                let mut candidates = Vec::new();
                if let Ok(resource) = app.path().resource_dir() {
                    candidates.push(resource.join("ui").join("dist"));
                }
                if let Ok(exe) = std::env::current_exe() {
                    if let Some(dir) = exe.parent() {
                        candidates.push(dir.join("ui").join("dist"));
                    }
                }
                config.adopt_ui_dist(&candidates);
            }
            // The folder chosen last session, unless the environment pins one.
            if std::env::var_os("JYNUU_WORKSPACE").is_none() {
                config.apply_saved_workspace();
            }
            // The models folder chosen in the model menu (possibly another
            // drive); JYNUU_MODELS_DIR stays the explicit override.
            if std::env::var_os("JYNUU_MODELS_DIR").is_none() {
                config.apply_saved_models_dir();
            }
            if !config.workspace.is_dir() {
                let _ = std::fs::create_dir_all(&config.workspace);
            }

            let state = jynuu_api::create_app(config.clone());
            let router = jynuu_api::router(state.clone());

            let (sender, receiver) = std::sync::mpsc::channel::<String>();
            let server_state = state.clone();
            tauri::async_runtime::spawn(async move {
                let listener = match tokio::net::TcpListener::bind((
                    config.host.as_str(),
                    config.port,
                ))
                .await
                {
                    Ok(listener) => listener,
                    Err(error) => {
                        let _ = sender.send(format!("http://127.0.0.1:8731?error={error}"));
                        return;
                    }
                };
                let address = listener
                    .local_addr()
                    .map(|addr| format!("http://{addr}"))
                    .unwrap_or_else(|_| "http://127.0.0.1:8731".to_string());
                let _ = sender.send(address.clone());
                tracing::info!("backend listening on {address}");

                let manager = server_state.manager.clone();
                let loaded = server_state.clone();
                tokio::spawn(async move {
                    let _ = manager.auto_load().await;
                    // The window is already up by now, so it is told what the
                    // engine settled on instead of keeping the "not loaded" it
                    // read while the load was still running.
                    jynuu_api::routes::announce(
                        &loaded,
                        jynuu_protocol::ServerEvent::ModelStatus {
                            status: manager.status().await,
                        },
                    );
                });

                // `POST /api/shutdown` unloads the engine and sets the flag;
                // this is what closes the listener, so the answer the UI got
                // is true. Closing the server ends the task, and the window
                // that asked to quit is closed by the UI itself.
                let stop = server_state.clone();
                let _ = axum::serve(listener, router)
                    .with_graceful_shutdown(async move { stop.wait_for_shutdown().await })
                    .await;
            });

            let url = receiver
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap_or_else(|_| "http://127.0.0.1:8731".to_string());

            let parsed: tauri::Url = url
                .parse()
                .unwrap_or_else(|_| "http://127.0.0.1:8731".parse().expect("static url"));

            // The packaged builds are told apart by their window title: CPU
            // and CUDA carry the variant name, the universal GPU build keeps
            // the plain product name.
            let product = jynuu_core::config::product_name();
            let _window = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(parsed))
                .title(format!(
                    "{} - {}",
                    product,
                    jynuu_core::catalog::default_entry().label
                ))
                .inner_size(1440.0, 940.0)
                .min_inner_size(960.0, 640.0)
                .build()?;

            *slot
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(state.clone());
            let _ = Arc::strong_count(&state);
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("the Tauri app must build");

    app.run(move |_handle, event| {
        if matches!(
            event,
            tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
        ) {
            let state = shutdown
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            if let Some(state) = state {
                // Kill the engine directly instead of awaiting the manager.
                // A load in flight holds the manager lock, and closing during
                // startup left the window gone but the app and its 8 GiB
                // engine alive until that load finished. The pid file is the
                // only thing the exit hook can trust: it is written before the
                // launch and names the engine this app owns.
                jynuu_llm::stop_recorded_engine(&state.config.data_dir);
            }
        }
    });
}
