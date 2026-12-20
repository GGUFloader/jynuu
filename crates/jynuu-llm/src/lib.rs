//! The inference layer: one trait, one managed engine, one mock for tests.

pub mod budget;
pub mod engine;
pub mod hardware;
pub mod llama_server;
pub mod manager;
pub mod mock;
pub mod planner;
pub mod recorder;
pub mod resource_planner;
pub mod types;

pub use budget::{budget_for, CallBudget};
pub use engine::{ChunkSink, InferenceEngine};
pub use hardware::{fit_context, HardwareProfile, Shortfall};
pub use llama_server::{find_llama_server, stop_recorded_engine, LlamaServerEngine};
pub use manager::{missing_model_message, preferred_model_path, ModelManager};
pub use mock::MockEngine;
pub use planner::{plan, ExecutionPlan, NoPlan};
pub use recorder::{CallRecord, RecordingEngine};
pub use types::{
    classify_failure, CallFailure, ChatMessage, ChatReply, ChatRequest, ChatStats, CountError,
    CountMethod, EngineInfo, MeasuredRequest, Measurement, PreparedRequest, Purpose, StreamChunk,
    WindowInfo,
};
