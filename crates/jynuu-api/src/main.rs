//! The standalone server. `cargo run -p jynuu-api` starts the backend and
//! serves the built UI; the Tauri shell spawns this same binary.

use jynuu_api::{create_app, router, AppState};
use jynuu_core::config::AppConfig;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> std::process::ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let mut config = AppConfig::from_env();
    // A folder chosen in the picker is remembered; an explicit JYNUU_WORKSPACE
    // is an instruction and still wins over that memory.
    if std::env::var_os("JYNUU_WORKSPACE").is_none() {
        config.apply_saved_workspace();
    }
    // The models folder chosen in the model menu (possibly another drive);
    // JYNUU_MODELS_DIR stays the explicit override.
    if std::env::var_os("JYNUU_MODELS_DIR").is_none() {
        config.apply_saved_models_dir();
    }
    if !config.workspace.is_dir() {
        if let Err(error) = std::fs::create_dir_all(&config.workspace) {
            eprintln!(
                "could not create the workspace {}: {error}",
                config.workspace.display()
            );
        }
    }

    let state = create_app(config.clone());
    let app = router(state.clone());

    let address = format!("{}:{}", config.host, config.port);
    let listener = match tokio::net::TcpListener::bind(&address).await {
        Ok(listener) => listener,
        Err(error) => {
            eprintln!("could not bind {address}: {error}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let bound = listener
        .local_addr()
        .map(|addr| addr.to_string())
        .unwrap_or(address);
    println!("JYNUU_SERVER_LISTENING=http://{bound}");
    tracing::info!("{} listening on http://{bound}", jynuu_core::config::APP_NAME);

    // Load the pinned model at startup. A missing model is reported on the
    // model chip, not as a crash: the UI has to come up to offer the download.
    let manager = state.manager.clone();
    let loaded_state = state.clone();
    tokio::spawn(async move {
        match manager.auto_load().await {
            Some(status) => {
                tracing::info!("model loaded: {:?}", status.path);
                jynuu_api::routes::announce(
                    &loaded_state,
                    jynuu_protocol::ServerEvent::ModelStatus { status },
                );
                // The first turn's first call prefills the whole system
                // message - persona plus catalog - and on a 35B MoE with
                // experts on the host that is ~22 s. Read it now, while the
                // window still says "loading", rather than after Enter.
                loaded_state.warm_prefix().await;
            }
            None => {
                // The real reason, not "no model found": a model that is on
                // disk but refused by the sizing gate is a different problem
                // and the log has to say so.
                let status = manager.status().await;
                let reason = status
                    .error
                    .clone()
                    .unwrap_or_else(|| jynuu_llm::missing_model_message(manager.config()));
                tracing::warn!("no model loaded yet: {reason}");
                // The refusal is a status too: the window draws the dot and the
                // message from it, and a socket that connected after this ran
                // would otherwise never hear about the model it cannot have.
                jynuu_api::routes::announce(
                    &loaded_state,
                    jynuu_protocol::ServerEvent::ModelStatus { status },
                );
            }
        }
    });

    if let Err(error) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(state.clone()))
        .await
    {
        eprintln!("server stopped: {error}");
        return std::process::ExitCode::FAILURE;
    }
    let _ = Arc::strong_count(&state);
    let _ = state.manager.unload().await;
    std::process::ExitCode::SUCCESS
}

/// Stop when the app is asked to, when the terminal is interrupted, or when
/// the process is terminated. All paths unload the engine: it is a child
/// process, and neither Windows nor Unix ends children with their parent.
///
/// The signal path is process-level and cannot be asserted in a unit test;
/// it is exercised by stopping a running server with `kill`.
async fn shutdown_signal(state: Arc<AppState>) {
    let requested = async {
        tokio::select! {
            _ = state.wait_for_shutdown() => {
                tracing::info!("shutdown requested over the API");
            }
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("interrupted");
            }
        }
    };
    // On Unix a service manager, a closed terminal or a plain `kill` sends
    // SIGTERM, which does not raise ctrl_c. Without this the server dies
    // without unloading the engine and leaves llama-server holding the model.
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut terminate) => {
                tokio::select! {
                    _ = requested => {}
                    _ = terminate.recv() => {
                        tracing::info!("terminated (SIGTERM)");
                    }
                }
            }
            Err(error) => {
                tracing::warn!("could not listen for SIGTERM: {error}");
                requested.await;
            }
        }
    }
    #[cfg(not(unix))]
    requested.await;
}
