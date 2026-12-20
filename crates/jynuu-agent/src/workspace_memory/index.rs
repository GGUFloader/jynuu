//! The index: files, chunks and knowledge, in one file under the data directory.
//!
//! It is derived data, so it is allowed to be lost. The layout is one JSON file
//! per workspace, written with a temp file and a rename, so a crash leaves the
//! previous index intact. Three failure modes are handled the same way - a
//! missing file is a first run, a schema number this build does not know is an
//! old index, and a file that does not parse is damage - and all three end in
//! "rebuild from the folder", never in "the project is broken".
//!
//! SQLite was the other option and was not taken: conversations there are
//! *owned* facts that must not be lost, while this is a cache that must be
//! cheap to drop. Writing the cache into the session database would make a
//! corrupt cache a corrupt conversation, and the mission of this module is the
//! opposite - the workspace stays untouched and the index is rebuildable.

use super::extract::{Format, Segment};
use super::identity::{hash_bytes, WorkspaceId};
use super::knowledge::{Anchor, KnowledgeItem, KnowledgeStatus, SourceReference};
use super::now_ms;
use jynuu_core::config::WORKSPACE_MEMORY_SCHEMA;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    pub id: String,
    pub path: String,
    pub anchor: Anchor,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRecord {
    /// Workspace-relative, forward slashes.
    pub path: String,
    pub size: u64,
    pub modified_ms: u64,
    /// FNV-1a of the body as it was read.
    pub hash: u64,
    pub format: Format,
    pub chunks: usize,
    pub indexed_ms: u64,
    /// Why a listed file has no text, when it has none. Never a claim that the
    /// content was understood.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceIndex {
    pub schema: u32,
    pub key: String,
    pub name: String,
    pub root: String,
    pub files: BTreeMap<String, FileRecord>,
    pub chunks: Vec<Chunk>,
    #[serde(default)]
    pub knowledge: Vec<KnowledgeItem>,
    pub last_sync_ms: u64,
    pub last_sync_files: usize,
    /// Where the slow rehash walk resumes, so every unchanged file is checked
    /// against its hash now and then without reading them all every turn.
    #[serde(default)]
    pub rehash_cursor: usize,
}

impl WorkspaceIndex {
    pub fn new(id: &WorkspaceId) -> Self {
        Self {
            schema: WORKSPACE_MEMORY_SCHEMA,
            key: id.key.clone(),
            name: id.name.clone(),
            root: id.root.clone(),
            files: BTreeMap::new(),
            chunks: Vec::new(),
            knowledge: Vec::new(),
            last_sync_ms: 0,
            last_sync_files: 0,
            rehash_cursor: 0,
        }
    }

    /// The chunks read from one path.
    ///
    /// Collected rather than returned as an iterator: the closure has to hold
    /// `path`, and an opaque return type that captures two lifetimes forces
    /// every caller to unify them - which `source_holds` cannot do, because its
    /// source comes from a different borrow than its index.
    pub fn chunks_for(&self, path: &str) -> Vec<&Chunk> {
        self.chunks.iter().filter(|chunk| chunk.path == path).collect()
    }

    /// Drop a file's record and every chunk read from it. The knowledge items
    /// are the caller's job, because whether they are stale or invalidated
    /// depends on whether the file changed or vanished.
    pub fn remove_file(&mut self, path: &str) -> bool {
        let removed = self.files.remove(path).is_some();
        self.chunks.retain(|chunk| chunk.path != path);
        removed
    }

    pub fn insert_file(&mut self, record: FileRecord, segments: Vec<Segment>) {
        self.remove_file(&record.path);
        let path = record.path.clone();
        for (number, segment) in segments.into_iter().enumerate() {
            if segment.text.trim().is_empty() {
                continue;
            }
            self.chunks.push(Chunk {
                id: format!("c_{}_{number}", hash_bytes(format!("{path}:{number}").as_bytes())),
                path: path.clone(),
                anchor: segment.anchor,
                text: segment.text,
            });
        }
        self.files.insert(path, record);
    }

    /// Keep one chunk per id, drop chunks whose file is gone, and drop a
    /// knowledge item that repeats another word for word.
    ///
    /// This is the compaction pass and it is also the repair pass: an index
    /// that lost a file record but kept its chunks would return text that no
    /// longer has a source, which is exactly the failure provenance exists to
    /// prevent.
    pub fn compact(&mut self) -> (usize, usize) {
        let before_chunks = self.chunks.len();
        let mut seen = std::collections::HashSet::new();
        self.chunks.retain(|chunk| {
            self.files.contains_key(&chunk.path)
                && !chunk.text.trim().is_empty()
                && seen.insert((chunk.path.clone(), chunk.anchor.clone()))
        });
        let before_knowledge = self.knowledge.len();
        let mut seen_items = std::collections::HashSet::new();
        self.knowledge.retain(|item| {
            !item.content.trim().is_empty()
                && seen_items.insert((item.content.clone(), item.sources.len()))
        });
        (before_chunks - self.chunks.len(), before_knowledge - self.knowledge.len())
    }

    /// Is this source still true? A quote has to still be in a chunk from that
    /// path. Without a quote, the file merely has to exist and be indexed.
    pub fn source_holds(&self, source: &SourceReference) -> bool {
        if !self.files.contains_key(&source.path) {
            return false;
        }
        match &source.quote {
            None => true,
            Some(quote) if quote.trim().is_empty() => true,
            Some(quote) => self
                .chunks_for(&source.path)
                .into_iter()
                .any(|chunk| chunk.text.contains(quote)),
        }
    }

    pub fn stale_count(&self) -> usize {
        self.knowledge
            .iter()
            .filter(|item| !item.status.is_live())
            .count()
    }

    pub fn document_count(&self) -> usize {
        self.files
            .values()
            .filter(|record| record.format.is_document())
            .count()
    }

    pub fn stats(&self, pending: usize, enabled: bool, paused: bool, size_bytes: u64) -> MemoryStats {
        MemoryStats {
            key: self.key.clone(),
            name: self.name.clone(),
            root: self.root.clone(),
            enabled,
            paused,
            files: self.files.len(),
            documents: self.document_count(),
            chunks: self.chunks.len(),
            knowledge: self.knowledge.len(),
            stale: self.stale_count(),
            pending,
            size_bytes,
            last_sync_ms: self.last_sync_ms,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySettings {
    pub enabled: bool,
    pub paused: bool,
}

impl Default for MemorySettings {
    fn default() -> Self {
        Self { enabled: true, paused: false }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SyncReport {
    pub scanned: usize,
    pub indexed: usize,
    pub rehashed: usize,
    pub unchanged: usize,
    pub removed: usize,
    pub secrets: usize,
    pub unsupported: usize,
    pub too_large: usize,
    pub renames: Vec<(String, String)>,
    pub pending: usize,
    pub stale: usize,
    pub errors: Vec<String>,
    /// The walk stopped at `MEMORY_MAX_FILES`.
    pub capped: bool,
    /// Extraction stopped at `MEMORY_MAX_CHUNKS`. A different limit from
    /// `capped`, so the panel can say which one was reached.
    pub chunk_capped: bool,
    pub skipped: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncMode {
    /// Metadata first, hash only when size or time moved; one bounded slice of
    /// unchanged files is still rehashed to catch an edit that preserved both.
    Fast,
    /// Hash every listed file. Used by a rebuild and by a repair.
    Deep,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryStats {
    pub key: String,
    pub name: String,
    pub root: String,
    pub enabled: bool,
    pub paused: bool,
    pub files: usize,
    pub documents: usize,
    pub chunks: usize,
    pub knowledge: usize,
    pub stale: usize,
    pub pending: usize,
    pub size_bytes: u64,
    pub last_sync_ms: u64,
}

pub enum Loaded {
    Index(Box<WorkspaceIndex>),
    Missing,
    /// Why it could not be used. The store has already moved the file aside.
    Corrupt(String),
}

pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn new(data_dir: &Path, id: &WorkspaceId) -> Self {
        Self {
            dir: data_dir
                .join("workspace-memory")
                .join(&id.key),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn index_path(&self) -> PathBuf {
        self.dir.join("index.json")
    }

    fn settings_path(&self) -> PathBuf {
        self.dir.join("settings.json")
    }

    fn temp_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}.tmp"))
    }

    pub fn load(&self) -> Loaded {
        let path = self.index_path();
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Loaded::Missing,
            Err(error) => return self.quarantine(&format!("could not read the index: {error}")),
        };
        match serde_json::from_slice::<WorkspaceIndex>(&bytes) {
            Ok(index) if index.schema == WORKSPACE_MEMORY_SCHEMA => Loaded::Index(Box::new(index)),
            Ok(index) => self.quarantine(&format!(
                "the index was written by schema {} and this build reads {WORKSPACE_MEMORY_SCHEMA}",
                index.schema
            )),
            Err(error) => self.quarantine(&format!("the index does not parse: {error}")),
        }
    }

    /// Move a bad index out of the way and say why. The file is kept, because
    /// diagnosing a damaged cache is easier with the damage than without it.
    fn quarantine(&self, reason: &str) -> Loaded {
        let path = self.index_path();
        let aside = self.dir.join(format!("index.corrupt-{}.json", now_ms()));
        let moved = std::fs::rename(&path, &aside).is_ok();
        Loaded::Corrupt(if moved {
            format!("{reason}; the damaged file is kept at {}", aside.display())
        } else {
            format!("{reason}; the damaged file could not be moved")
        })
    }

    pub fn save(&self, index: &WorkspaceIndex) -> Result<(), String> {
        std::fs::create_dir_all(&self.dir).map_err(|error| error.to_string())?;
        let bytes = serde_json::to_vec(index).map_err(|error| error.to_string())?;
        let temp = self.temp_path("index.json");
        std::fs::write(&temp, &bytes).map_err(|error| error.to_string())?;
        std::fs::rename(&temp, self.index_path()).map_err(|error| error.to_string())
    }

    pub fn load_settings(&self) -> MemorySettings {
        std::fs::read(self.settings_path())
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default()
    }

    pub fn save_settings(&self, settings: &MemorySettings) -> Result<(), String> {
        std::fs::create_dir_all(&self.dir).map_err(|error| error.to_string())?;
        let bytes = serde_json::to_vec(settings).map_err(|error| error.to_string())?;
        let temp = self.temp_path("settings.json");
        std::fs::write(&temp, bytes).map_err(|error| error.to_string())?;
        std::fs::rename(&temp, self.settings_path()).map_err(|error| error.to_string())
    }

    /// Delete the index and the settings for this workspace. The original
    /// folder is not touched: this is "forget", not "delete".
    pub fn clear(&self) -> Result<(), String> {
        match std::fs::remove_dir_all(&self.dir) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error.to_string()),
        }
    }

    pub fn size_bytes(&self) -> u64 {
        fn walk(dir: &Path) -> u64 {
            std::fs::read_dir(dir)
                .map(|entries| {
                    entries
                        .filter_map(Result::ok)
                        .map(|entry| match entry.metadata() {
                            Ok(meta) if meta.is_dir() => walk(&entry.path()),
                            Ok(meta) => meta.len(),
                            Err(_) => 0,
                        })
                        .sum()
                })
                .unwrap_or(0)
        }
        walk(&self.dir)
    }
}

/// Mark every item that names a changed file, and say how many moved.
pub fn mark_stale_naming(index: &mut WorkspaceIndex, path: &str) -> usize {
    let mut count = 0;
    for item in &mut index.knowledge {
        if item.names(path) && item.status.is_live() {
            item.mark_stale();
            count += 1;
        }
    }
    count
}

/// A deleted source is stronger than a changed one: the item is invalidated,
/// not merely stale.
pub fn invalidate_naming(index: &mut WorkspaceIndex, path: &str) -> usize {
    let mut count = 0;
    for item in &mut index.knowledge {
        if item.names(path) && item.status != KnowledgeStatus::Invalidated {
            item.invalidate();
            count += 1;
        }
    }
    count
}

/// A rename proven by an identical content hash. The source paths move; the
/// items do not become verified again, because nothing has been re-read.
pub fn rename_sources(index: &mut WorkspaceIndex, from: &str, to: &str) -> usize {
    let mut count = 0;
    for item in &mut index.knowledge {
        for source in &mut item.sources {
            if source.path == from {
                source.path = to.to_string();
                count += 1;
            }
        }
        if item.names(to) {
            item.mark_stale();
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id() -> WorkspaceId {
        WorkspaceId {
            key: "0123456789abcdef".into(),
            name: "project".into(),
            root: "C:/project".into(),
        }
    }

    fn record(path: &str) -> FileRecord {
        FileRecord {
            path: path.into(),
            size: 10,
            modified_ms: 1,
            hash: 42,
            format: Format::Markdown,
            chunks: 1,
            indexed_ms: now_ms(),
            note: None,
        }
    }

    fn segment(text: &str) -> Segment {
        Segment { anchor: Anchor::Lines { start: 1, end: 1 }, text: text.into() }
    }

    #[test]
    fn a_saved_index_loads_again() {
        let dir = std::env::temp_dir().join(format!("jynuu-index-{}", uuid::Uuid::new_v4()));
        let store = Store::new(&dir, &id());
        let mut index = WorkspaceIndex::new(&id());
        index.insert_file(record("notes.md"), vec![segment("hello")]);
        store.save(&index).unwrap();
        match store.load() {
            Loaded::Index(loaded) => {
                assert_eq!(loaded.files.len(), 1);
                assert_eq!(loaded.chunks.len(), 1);
            }
            _ => panic!("the index should load"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_damaged_index_is_moved_aside_and_the_caller_is_told_to_rebuild() {
        let dir = std::env::temp_dir().join(format!("jynuu-index-bad-{}", uuid::Uuid::new_v4()));
        let store = Store::new(&dir, &id());
        std::fs::create_dir_all(store.dir()).unwrap();
        std::fs::write(store.index_path(), b"{not json").unwrap();
        match store.load() {
            Loaded::Corrupt(reason) => assert!(reason.contains("does not parse"), "{reason}"),
            _ => panic!("damage must be reported, not hidden"),
        }
        assert!(!store.index_path().exists());
        assert!(std::fs::read_dir(store.dir()).unwrap().count() >= 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_older_schema_is_a_rebuild_and_not_a_crash() {
        let dir = std::env::temp_dir().join(format!("jynuu-index-old-{}", uuid::Uuid::new_v4()));
        let store = Store::new(&dir, &id());
        let mut index = WorkspaceIndex::new(&id());
        index.schema = 0;
        store.save(&index).unwrap();
        assert!(matches!(store.load(), Loaded::Corrupt(_)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compaction_drops_a_chunk_whose_file_is_gone() {
        let mut index = WorkspaceIndex::new(&id());
        index.insert_file(record("a.md"), vec![segment("one")]);
        index.chunks.push(Chunk {
            id: "orphan".into(),
            path: "gone.md".into(),
            anchor: Anchor::Whole,
            text: "no source".into(),
        });
        let (chunks, _) = index.compact();
        assert_eq!(chunks, 1);
        assert!(index.chunks.iter().all(|chunk| chunk.path == "a.md"));
    }

    #[test]
    fn a_changed_file_marks_the_knowledge_that_names_it_stale() {
        let mut index = WorkspaceIndex::new(&id());
        let mut item = KnowledgeItem::observed(
            &index.key,
            "The store uses SQLite.",
            super::super::knowledge::KnowledgeType::Semantic,
            vec![SourceReference::file("store/lib.rs")],
        );
        item.verify(false);
        index.knowledge.push(item);
        assert_eq!(mark_stale_naming(&mut index, "store/lib.rs"), 1);
        assert_eq!(index.knowledge[0].status, KnowledgeStatus::Stale);
        assert_eq!(index.stale_count(), 1);
    }

    #[test]
    fn a_deleted_source_invalidates_instead_of_only_ageing() {
        let mut index = WorkspaceIndex::new(&id());
        index.knowledge.push(KnowledgeItem::observed(
            &index.key,
            "Config lives in settings.toml.",
            super::super::knowledge::KnowledgeType::Convention,
            vec![SourceReference::file("settings.toml")],
        ));
        invalidate_naming(&mut index, "settings.toml");
        assert_eq!(index.knowledge[0].status, KnowledgeStatus::Invalidated);
    }

    #[test]
    fn a_quote_is_what_makes_a_source_checkable() {
        let mut index = WorkspaceIndex::new(&id());
        index.insert_file(
            record("src/lib.rs"),
            vec![segment("use rusqlite::Connection;")],
        );
        assert!(index.source_holds(&SourceReference::at(
            "src/lib.rs",
            Anchor::Whole,
            "rusqlite"
        )));
        assert!(!index.source_holds(&SourceReference::at(
            "src/lib.rs",
            Anchor::Whole,
            "postgres"
        )));
        assert!(!index.source_holds(&SourceReference::file("src/gone.rs")));
    }

    #[test]
    fn clearing_the_store_leaves_the_workspace_alone() {
        let base = std::env::temp_dir().join(format!("jynuu-index-clear-{}", uuid::Uuid::new_v4()));
        let workspace = base.join("project");
        let data = base.join("data");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(workspace.join("keep.md"), "still here").unwrap();
        let store = Store::new(&data, &WorkspaceId::of(&workspace));
        store.save(&WorkspaceIndex::new(&id())).unwrap();
        store.clear().unwrap();
        assert!(!store.index_path().exists());
        assert_eq!(
            std::fs::read_to_string(workspace.join("keep.md")).unwrap(),
            "still here"
        );
        let _ = std::fs::remove_dir_all(&base);
    }
}
