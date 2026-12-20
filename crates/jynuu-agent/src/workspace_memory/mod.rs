//! What earlier tasks learned about a folder, kept apart from the task itself.
//!
//! Two memories exist and they are not the same thing. A *run* is one request:
//! `run_state` owns it, and it ends when the turn ends. A *workspace* outlives
//! every turn and every conversation in it, so what one task verified is
//! available to the next one without reading the same files again.
//!
//! The rules that make this safe:
//!
//! - **Nothing here is a fact about the disk until a check says so.** A chunk
//!   carries the file, anchor and content hash it was read from; a knowledge
//!   item carries the sources it was derived from. A changed file makes the
//!   items that name it stale, and `recheck` is what clears that, not the
//!   passage of time.
//! - **The index is derived, so it can be thrown away.** It lives under the
//!   app's data directory, never in the project, and a corrupt index is moved
//!   aside and rebuilt from the files. The workspace is never touched.
//! - **A folder is not automatically safe to read.** Secret-bearing names and
//!   private-key bodies are excluded before extraction, and an unsupported or
//!   binary file is inventoried without pretending its contents were read.
//! - **Retrieval says what it did.** The ranking is lexical (BM25 plus exact
//!   matches), never called semantic, and no embedding model is loaded beside
//!   the engine.

pub mod extract;
pub mod identity;
pub mod index;
pub mod knowledge;
pub mod manager;
pub mod project;
pub mod retrieval;
pub mod scanner;

pub use extract::{Format, Segment};
pub use index::{FileRecord, MemoryStats, Store, SyncMode, SyncReport, WorkspaceIndex};
pub use knowledge::{Anchor, Confidence, KnowledgeItem, KnowledgeStatus, KnowledgeType, SourceReference};
pub use manager::WorkspaceMemory;
pub use project::{project_note, ProjectNote};
pub use retrieval::Hit;

/// Unix milliseconds. One clock for the index, the items and the sync report.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or(0)
}
