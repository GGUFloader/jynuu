//! One model, one runtime, one lock.
//!
//! The rule from the Python app survives verbatim: never create a second
//! engine. A load is serialized, an unload waits for the load, and every chat
//! call goes through the same `Arc<dyn InferenceEngine>`. The UI's model chip
//! reads this manager, not a guess.

use crate::engine::InferenceEngine;
use crate::llama_server::LlamaServerEngine;
use crate::mock::MockEngine;
use crate::types::WindowInfo;
use jynuu_core::config::AppConfig;
use jynuu_core::catalog::default_entry;
use jynuu_core::{identify_model, LoaderError, Result};
use jynuu_protocol::ModelStatus;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock};

pub struct ModelManager {
    config: AppConfig,
    engine: RwLock<Option<Arc<dyn InferenceEngine>>>,
    load_lock: Mutex<()>,
    last_tps: AtomicU64,
    last_error: RwLock<Option<String>>,
}

impl ModelManager {
    pub fn new(config: AppConfig) -> Arc<Self> {
        Arc::new(Self {
            config,
            engine: RwLock::new(None),
            load_lock: Mutex::new(()),
            last_tps: AtomicU64::new(0),
            last_error: RwLock::new(None),
        })
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    pub async fn engine(&self) -> Option<Arc<dyn InferenceEngine>> {
        self.engine.read().await.clone()
    }

    /// Put a specific engine in place of whatever is loaded.
    ///
    /// The app loads through `load`; tests and harnesses that need a scripted
    /// engine (a rejection at one exact call, a truncated finish) install it
    /// here so every turn path reads it from the same place as a real model.
    pub async fn install_engine(&self, engine: Arc<dyn InferenceEngine>) {
        *self.engine.write().await = Some(engine);
    }

    /// The fitted context window of the running engine, or `None` when no
    /// engine is loaded.
    pub async fn window(&self) -> Option<WindowInfo> {
        self.engine
            .read()
            .await
            .as_ref()
            .map(|engine| engine.window())
    }

    pub fn record_decode_tps(&self, tps: Option<f64>) {
        if let Some(tps) = tps.filter(|tps| tps.is_finite() && *tps > 0.0) {
            self.last_tps.store(tps.to_bits(), Ordering::Relaxed);
        }
    }

    pub fn decode_tps(&self) -> Option<f64> {
        let bits = self.last_tps.load(Ordering::Relaxed);
        (bits != 0).then(|| f64::from_bits(bits))
    }

    /// Load the model. `path` is what the user picked; `None` uses the
    /// remembered selection or the first supported file in the models folder.
    pub async fn load(&self, path: Option<PathBuf>) -> Result<ModelStatus> {
        let _guard = self.load_lock.lock().await;

        // Loading the model that is already running is not a reload. The chip,
        // the settings button and the startup auto-load all ask, and tearing
        // down a 10 GiB engine to read the same file again is the most
        // expensive no-op in the app.
        let resolved = if self.config.mock_model {
            None
        } else {
            path.map(|path| jynuu_core::config::plain_path(&path))
                .or_else(|| self.config.discover_model())
        };
        if let Some(resolved) = resolved.as_ref() {
            let loaded = {
                let engine = self.engine.read().await;
                engine.as_ref().map(|engine| engine.info().model_path)
            };
            if loaded.as_deref() == Some(resolved.display().to_string().as_str()) {
                return Ok(self.status().await);
            }
        }

        // Check the file *before* the running engine is torn down. A path this
        // build refuses is a refusal; it must not also cost the model that was
        // working, which is what "I chose another model and now nothing is
        // loaded" was.
        if !self.config.mock_model {
            let path = resolved
                .as_ref()
                .ok_or_else(|| LoaderError::Model(missing_model_message(&self.config)))?;
            check_model_path(&self.config, path)?;
        }

        // The choice is remembered when it is made, not when it succeeds. A
        // load takes minutes for a model this size, and quitting during one is the
        // normal way to lose a choice the next launch should have started with.
        let previous = self.config.remembered_model();
        if let Some(path) = resolved.as_ref() {
            self.config.remember_model(path);
        }

        self.unload_inner().await;

        let engine: Arc<dyn InferenceEngine> = if self.config.mock_model {
            Arc::new(MockEngine::new())
        } else {
            let path = resolved.as_ref().expect("a real load has a path");
            match LlamaServerEngine::launch(&self.config, path).await {
                Ok(engine) => Arc::new(engine),
                Err(error) => {
                    // A model that will not start must not become the model the
                    // next launch tries first; the one that was chosen before
                    // it is still the better guess.
                    match &previous {
                        Some(previous) => self.config.remember_model(previous),
                        None => self.config.forget_model(),
                    }
                    return Err(error);
                }
            }
        };

        *self.engine.write().await = Some(engine);
        *self.last_error.write().await = None;
        Ok(self.status().await)
    }

    pub async fn auto_load(&self) -> Option<ModelStatus> {
        let path = if self.config.mock_model {
            None
        } else {
            Some(self.config.discover_model()?)
        };
        match self.load(path).await {
            Ok(status) => Some(status),
            Err(error) => {
                *self.last_error.write().await = Some(error.to_string());
                None
            }
        }
    }

    pub async fn unload(&self) -> Result<()> {
        let _guard = self.load_lock.lock().await;
        self.unload_inner().await;
        Ok(())
    }

    async fn unload_inner(&self) {
        let existing = self.engine.write().await.take();
        if let Some(engine) = existing {
            let _ = engine.unload().await;
        }
    }

    /// What the loaded model can be asked for, or `None` when nothing is.
    ///
    /// Read from the engine rather than from the file: the profile was already
    /// walked at launch, and walking a GGUF header to answer a route is a
    /// 64 MiB read for a fact that cannot have changed.
    pub async fn profile(&self) -> Option<jynuu_core::profile::ModelProfile> {
        self.engine
            .read()
            .await
            .as_ref()
            .map(|engine| engine.info().profile)
    }

    pub async fn status(&self) -> ModelStatus {
        let engine = self.engine.read().await.clone();
        match engine {
            Some(engine) => {
                let info = engine.info();
                let vram = jynuu_core::gpu::nvidia_vram();
                ModelStatus {
                    loaded: true,
                    path: Some(info.model_path),
                    // The file's own name, not the catalogue label: a status
                    // panel that always said one model's name was reporting the
                    // app's hope, not the engine.
                    label: Some(info.profile.label.clone()),
                    quant: Some(info.quant),
                    context: Some(info.context),
                    gpu_layers: Some(info.gpu_layers),
                    backend: Some(info.backend),
                    vram_used_gb: vram.map(|v| v.used_gb),
                    error: None,
                    thinking_supported: Some(info.profile.thinking_control()),
                    tier: Some(info.profile.tier.as_str().to_string()),
                }
            }
            None => ModelStatus {
                loaded: false,
                label: Some(default_entry().label.to_string()),
                error: self.last_error.read().await.clone(),
                ..ModelStatus::default()
            },
        }
    }
}

pub fn missing_model_message(config: &AppConfig) -> String {
    format!(
        "No model found. Download one from the model menu, or put a supported file in {} \
         ({}).\nThe models this build supports are: {}.",
        config.models_dir.display(),
        default_entry().files[0].filename,
        jynuu_core::catalog::supported_labels()
    )
}

/// The file this build would load first, exposed for the API's "download" hint.
pub fn preferred_model_path(config: &AppConfig) -> PathBuf {
    config.models_dir.join(default_entry().files[0].filename)
}

/// A tiny guard used by tests and the API: refuse a path the gate rejects
/// before any process is started, and before a running engine is torn down.
pub fn check_model_path(config: &AppConfig, path: &Path) -> Result<()> {
    if !path.is_file() {
        return Err(LoaderError::Model(format!(
            "model file not found: {}",
            path.display()
        )));
    }
    if !config.allow_any_model && identify_model(path).is_none() {
        return Err(LoaderError::Model(format!(
            "{} is not a model this build supports ({}). Set JYNUU_ALLOW_ANY_MODEL=1 only \
             for development.",
            path.display(),
            jynuu_core::catalog::supported_labels()
        )));
    }
    // A split model whose back half is missing is not a model the engine can
    // open, and llama.cpp says so in a way that reads like a corrupt download.
    // Say which file is missing instead.
    if let Some(missing) = jynuu_core::catalog::missing_shards(path) {
        return Err(LoaderError::Model(format!(
            "{} is missing {}. Download the model again from the model menu; a partial \
             download is never renamed into place.",
            path.display(),
            missing.join(", ")
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn reloading_the_engine_changes_the_window_revision() {
        let mut config = AppConfig::from_env();
        config.mock_model = true;
        config.model_path = None;
        config.data_dir = std::env::temp_dir().join(format!(
            "gguf-window-revision-{}",
            std::process::id()
        ));
        let manager = ModelManager::new(config);
        assert!(manager.window().await.is_none());

        manager.load(None).await.expect("mock load");
        let first = manager.window().await.expect("a loaded window");
        assert_eq!(first.per_sequence, jynuu_core::config::DEFAULT_CONTEXT);

        manager.load(None).await.expect("mock reload");
        let second = manager.window().await.expect("a reloaded window");
        assert_ne!(first.engine_revision, second.engine_revision);
        let _ = std::fs::remove_dir_all(&manager.config().data_dir);
    }
}
