//! Core types and policy shared by the Rust crates.
//!
//! This crate is the Rust port of the parts of `jynuu/core` that are not
//! an engine and not an API: configuration, the model catalogue, mode
//! detection, presets, token cleaning and small text helpers.

pub mod catalog;
pub mod config;
pub mod error;
pub mod fanout;
pub mod gguf;
pub mod gpu;
pub mod json;
pub mod modes;
pub mod presets;
pub mod profile;
pub mod prompt;
pub mod tensors;
pub mod token_cleaner;
pub mod triage;

pub use catalog::{
    catalog_entries, entry_by_id, entry_for_path, entry_present, identify_model, missing_files,
    missing_shards, model_bytes, shard_paths, CatalogEntry, ModelFile, ModelIdentity, CATALOG,
};
pub use config::{
    plain_path, AppConfig, BuildVariant, ReasoningEffort, Sampling, TurnClass, APP_NAME,
    APP_VERSION, BUILD_VARIANT, CPU_ONLY_BUILD, DEFAULT_CONTEXT, MAX_CONTEXT, MAX_EXTRACT_CHARS,
    MAX_TOKENS, THINK_BUDGET_CEILING, THINK_BUDGET_MESSAGE,
};
pub use error::{LoaderError, Result};
pub use fanout::Fanout;
pub use gguf::{read_header, GgufHeader};
pub use modes::{
    code_files, mode_of_files, mode_of_prompt, mode_of_workspace, office_counts, office_files,
    remembered_mode, remember_mode, reset_memory, resolve_mode, workspace_counts,
    workspace_has_code, ResolvedMode,
};
pub use presets::{default_preset, AgentPreset, DEFAULT_PRESET_ID};
pub use profile::{parse_billions, profile_for, ModelProfile, ModelTier};
pub use tensors::{read_inventory, ClassBytes, TensorClass, TensorInventory};
pub use triage::triage;
