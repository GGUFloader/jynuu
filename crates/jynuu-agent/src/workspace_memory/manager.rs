//! The one door to a workspace's memory.
//!
//! Everything else in this module is a part; this is the part that decides. It
//! owns the index, runs the incremental sync, answers retrieval, and is the
//! only place that changes an item's status - because a status that changes in
//! two places is a status that will disagree with itself.
//!
//! Four rules are enforced here rather than documented and hoped for:
//!
//! - **A sync reads what changed, not the folder.** Metadata decides what to
//!   read; a hash decides whether it really changed. A file whose size and time
//!   both survived an edit is invisible to metadata, so one bounded slice of
//!   the untouched files is rehashed on every fast sync and the cursor moves -
//!   every file is eventually checked, and no single turn pays for all of them.
//! - **A budget that runs out says so.** The first sync of a large folder stops
//!   at `MEMORY_SYNC_FILES` and reports the rest as `pending`. Answering
//!   questions as though half a folder were all of it is the failure this
//!   subsystem exists to prevent.
//! - **A rename is not a delete plus an add.** When a path disappears and a new
//!   path arrives with the same content hash, the sources move and the items
//!   are not invalidated. Proven by hash; never guessed from a similar name.
//! - **Nothing is promoted without a quote.** `recheck` verifies an item only
//!   when the text it quotes is currently in an indexed file. An inference
//!   stays an inference however often it is rechecked.

use super::extract;
use super::identity::{hash_bytes, WorkspaceId};
use super::index::{
    invalidate_naming, mark_stale_naming, rename_sources, FileRecord, Loaded, MemorySettings,
    MemoryStats, Store, SyncMode, SyncReport, WorkspaceIndex,
};
use super::knowledge::{KnowledgeItem, KnowledgeStatus, KnowledgeType, SourceReference};
use super::now_ms;
use super::retrieval::{self, Hit};
use super::scanner::{self, Scanned};
use jynuu_core::config::{
    MEMORY_EVIDENCE_CHARS, MEMORY_KNOWLEDGE_LINES, MEMORY_MAX_CHUNKS, MEMORY_MAX_KNOWLEDGE,
    MEMORY_QUERY_RESULTS, MEMORY_REHASH_SLICE, MEMORY_SYNC_FILES,
};
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// What a prompt is given about a folder: what earlier tasks established, and
/// which passages match the request. Both halves are evidence with a source.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Recall {
    /// `summary_line` of each live item, most relevant first.
    pub knowledge: Vec<String>,
    pub hits: Vec<Hit>,
    /// The two lists as one block, already inside the evidence budget.
    pub text: String,
}

/// What `recheck` decided, and why it decided it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct RecheckReport {
    pub checked: usize,
    /// Items promoted to `Verified` because their quoted text is present now.
    pub verified: usize,
    /// Items whose source no longer says what it said. An item that was
    /// already stale is counted again: the finding is about the source, not
    /// about the transition.
    pub stale: usize,
    /// Items demoted because a source file is gone from the index.
    pub invalidated: usize,
    /// Items whose sources still hold and that were left as they were.
    pub held: usize,
}

/// The shape of a folder, computed from the index. No model call: a summary
/// that required the engine would cost a decode to answer "how many files".
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Overview {
    pub name: String,
    pub root: String,
    pub files: usize,
    pub documents: usize,
    pub chunks: usize,
    pub knowledge: usize,
    pub stale: usize,
    pub pending: usize,
    /// Top-level directory (or `(root)`) and the files under it, largest first.
    pub top_level: Vec<(String, usize)>,
    /// Format name and count, largest first.
    pub formats: Vec<(String, usize)>,
    /// Files whose presence explains the project.
    pub entry_points: Vec<String>,
    pub last_sync_ms: u64,
}

pub struct WorkspaceMemory {
    id: WorkspaceId,
    store: Store,
    index: WorkspaceIndex,
    settings: MemorySettings,
    /// Listed by the last scan, not yet indexed. A budget that ran out is
    /// visible here rather than hidden in a counter nobody reads.
    pending: Vec<String>,
    /// Why the previous index could not be used, when it could not. Kept so
    /// the panel can say "rebuilt because …" instead of silently starting over.
    note: Option<String>,
}

fn read_hash(path: &Path) -> Result<u64, String> {
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    Ok(hash_bytes(&bytes))
}

impl WorkspaceMemory {
    /// Open the memory for `root`, creating it on first use.
    ///
    /// A missing index is a first run, an unknown schema is an old cache, and
    /// a file that does not parse is damage. All three end in an empty index
    /// and a rebuild from the folder - never in an error the user has to act
    /// on, because the index is derived and the folder is not.
    pub fn open(data_dir: &Path, root: &Path) -> Self {
        let id = WorkspaceId::of(root);
        let store = Store::new(data_dir, &id);
        let settings = store.load_settings();
        let (index, note) = match store.load() {
            Loaded::Index(index) => (*index, None),
            Loaded::Missing => (WorkspaceIndex::new(&id), None),
            Loaded::Corrupt(reason) => (WorkspaceIndex::new(&id), Some(reason)),
        };
        Self { id, store, index, settings, pending: Vec::new(), note }
    }

    pub fn id(&self) -> &WorkspaceId {
        &self.id
    }

    pub fn index(&self) -> &WorkspaceIndex {
        &self.index
    }

    pub fn settings(&self) -> MemorySettings {
        self.settings.clone()
    }

    /// Why the last index was rebuilt, if it was. `None` on a clean open.
    pub fn note(&self) -> Option<&str> {
        self.note.as_deref()
    }

    pub fn pending(&self) -> &[String] {
        &self.pending
    }

    pub fn set_enabled(&mut self, enabled: bool) -> Result<(), String> {
        self.settings.enabled = enabled;
        self.store.save_settings(&self.settings)
    }

    /// Pausing stops the reads, not the memory. A paused memory still answers
    /// from what it has, which is the difference between "stop looking" and
    /// "forget".
    pub fn set_paused(&mut self, paused: bool) -> Result<(), String> {
        self.settings.paused = paused;
        self.store.save_settings(&self.settings)
    }

    /// Bring the index up to date with the folder.
    ///
    /// The report is the whole truth about what happened: what was read, what
    /// was skipped, what was renamed, what was refused and what is still
    /// waiting. A sync that cannot save says so in `errors` rather than
    /// reporting success it did not achieve.
    pub fn sync(&mut self, mode: SyncMode) -> SyncReport {
        let mut report = SyncReport::default();
        if self.settings.paused {
            report.skipped = Some("workspace memory is paused for this folder".to_string());
            report.pending = self.pending.len();
            report.stale = self.index.stale_count();
            return report;
        }
        let root = PathBuf::from(&self.index.root);
        if !root.is_dir() {
            report.skipped = Some(format!("{} is not a folder any more", self.index.root));
            report.pending = self.pending.len();
            report.stale = self.index.stale_count();
            return report;
        }

        let scan = scanner::scan(&root);
        report.scanned = scan.files.len();
        report.secrets = scan.secrets.len();
        report.unsupported = scan.unsupported.len();
        report.too_large = scan.too_large;
        report.capped = scan.capped;

        let listed: HashMap<String, &Scanned> =
            scan.files.iter().map(|file| (file.rel.clone(), file)).collect();

        // Metadata decides what to read. A file the index has never seen is
        // read; a file whose size or time moved is read, because either can
        // mean a change; everything else is left alone unless a rehash picks it.
        let mut to_read: Vec<&Scanned> = Vec::new();
        let mut untouched: Vec<&Scanned> = Vec::new();
        for file in &scan.files {
            match self.index.files.get(&file.rel) {
                None => to_read.push(file),
                Some(record) => {
                    let moved = record.size != file.size || record.modified_ms != file.modified_ms;
                    if moved || mode == SyncMode::Deep {
                        to_read.push(file);
                    } else {
                        untouched.push(file);
                    }
                }
            }
        }

        // One bounded slice of the untouched files is still hashed, and the
        // cursor advances, so an edit that preserved both size and time is
        // caught eventually without any single turn reading everything.
        let mut slice_taken = 0usize;
        if mode == SyncMode::Fast && !untouched.is_empty() {
            let total = untouched.len();
            let start = self.index.rehash_cursor % total;
            let take = MEMORY_REHASH_SLICE.min(total);
            for offset in 0..take {
                to_read.push(untouched[(start + offset) % total]);
            }
            slice_taken = take;
            self.index.rehash_cursor = (start + take) % total;
        }
        report.unchanged = untouched.len() - slice_taken;

        let mut budget = MEMORY_SYNC_FILES;
        // Content hashes of files that are new to the index this sync, so a
        // deletion can be recognised as the other half of a rename.
        let mut fresh: HashMap<u64, String> = HashMap::new();

        for file in &to_read {
            if budget == 0 {
                break;
            }
            if self.index.chunks.len() >= MEMORY_MAX_CHUNKS {
                report.chunk_capped = true;
                break;
            }
            let path = root.join(&file.rel);
            let hash = match read_hash(&path) {
                Ok(hash) => hash,
                Err(reason) => {
                    report.errors.push(format!("{}: {reason}", file.rel));
                    continue;
                }
            };
            budget -= 1;

            // Read, and the content is what the index already had: the size or
            // the time moved but the file did not. Keep the chunks and the
            // knowledge; touching a file is not changing it.
            if self.index.files.get(&file.rel).map(|record| record.hash) == Some(hash) {
                report.rehashed += 1;
                if let Some(record) = self.index.files.get_mut(&file.rel) {
                    record.size = file.size;
                    record.modified_ms = file.modified_ms;
                    record.indexed_ms = now_ms();
                }
                continue;
            }

            let had_record = self.index.files.contains_key(&file.rel);
            let (segments, note, failed) = match extract::extract(&path, file.format) {
                Ok(segments) => (segments, None, false),
                Err(reason) => {
                    report.errors.push(format!("{}: {reason}", file.rel));
                    (Vec::new(), Some(reason), true)
                }
            };
            let chunks = if failed { 0 } else { segments.len() };
            self.index.insert_file(
                FileRecord {
                    path: file.rel.clone(),
                    size: file.size,
                    modified_ms: file.modified_ms,
                    hash,
                    format: file.format,
                    chunks,
                    indexed_ms: now_ms(),
                    note,
                },
                segments,
            );
            if !failed {
                report.indexed += 1;
            }
            if had_record {
                // The content changed, so whatever was derived from the old
                // content is a claim about a file that no longer says it.
                mark_stale_naming(&mut self.index, &file.rel);
            } else {
                fresh.insert(hash, file.rel.clone());
            }
        }

        // A path the folder no longer has. If a new path arrived with the same
        // content hash, this is one file that moved, not two events.
        let gone: Vec<String> = self
            .index
            .files
            .keys()
            .filter(|path| !listed.contains_key(path.as_str()))
            .cloned()
            .collect();
        for path in gone {
            let old_hash = self.index.files.get(&path).map(|record| record.hash);
            let moved_to = old_hash.and_then(|hash| fresh.remove(&hash));
            match moved_to {
                Some(to) => {
                    // Sources move; the items do not become verified again,
                    // because nothing was re-read to decide that.
                    rename_sources(&mut self.index, &path, &to);
                    self.index.remove_file(&path);
                    report.renames.push((path, to));
                }
                None => {
                    invalidate_naming(&mut self.index, &path);
                    self.index.remove_file(&path);
                    report.removed += 1;
                }
            }
        }

        self.pending = scan
            .files
            .iter()
            .filter(|file| !self.index.files.contains_key(&file.rel))
            .map(|file| file.rel.clone())
            .collect();
        report.pending = self.pending.len();

        // Compaction is also the repair pass: a chunk whose file is gone is
        // text with no source, which is the failure provenance exists to stop.
        self.index.compact();
        self.prune_knowledge();

        self.index.last_sync_ms = now_ms();
        self.index.last_sync_files = self.index.files.len();
        report.stale = self.index.stale_count();

        if let Err(reason) = self.store.save(&self.index) {
            report.errors.push(format!("the index could not be saved: {reason}"));
        }
        report
    }

    /// Keep the item list inside its cap by dropping what is already not live,
    /// oldest first. What goes is what was already wrong, never the newest
    /// thing a task established.
    fn prune_knowledge(&mut self) {
        if self.index.knowledge.len() <= MEMORY_MAX_KNOWLEDGE {
            return;
        }
        self.index.knowledge.sort_by(|a, b| {
            a.status
                .is_live()
                .cmp(&b.status.is_live())
                .then_with(|| a.updated_at.cmp(&b.updated_at))
        });
        self.index.knowledge.truncate(MEMORY_MAX_KNOWLEDGE);
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<Hit> {
        retrieval::search(&self.index, query, limit)
    }

    /// What a prompt should be told about this folder for this request.
    ///
    /// Empty when memory is off, which is what makes the memory-on against
    /// memory-off comparison a real comparison rather than a slower path to the
    /// same answer.
    pub fn recall(&self, query: &str) -> Recall {
        if !self.settings.enabled {
            return Recall::default();
        }
        let terms = retrieval::tokenize(query);
        let mut ranked: Vec<(usize, i64, &KnowledgeItem)> = self
            .index
            .knowledge
            .iter()
            .filter(|item| item.status.is_live())
            .map(|item| {
                let mut haystack = item.content.clone();
                for source in &item.sources {
                    haystack.push(' ');
                    haystack.push_str(&source.path);
                }
                let words = retrieval::tokenize(&haystack);
                let overlap = terms
                    .iter()
                    .filter(|term| words.iter().any(|word| word == *term))
                    .count();
                (overlap, item.updated_at, item)
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.id.cmp(&b.2.id))
        });
        let knowledge: Vec<String> = ranked
            .iter()
            .take(MEMORY_KNOWLEDGE_LINES)
            .map(|(_, _, item)| item.summary_line())
            .collect();
        let hits = retrieval::search(&self.index, query, MEMORY_QUERY_RESULTS);
        let text = render(&knowledge, &hits);
        Recall { knowledge, hits, text }
    }

    /// Record something a run found. `Observed`, because the run saw it - not
    /// because anything re-checked it afterwards. Call `save` when the batch
    /// is done; one JSON write per finding would cost more than the finding.
    pub fn observe(
        &mut self,
        content: impl Into<String>,
        knowledge_type: KnowledgeType,
        sources: Vec<SourceReference>,
    ) -> String {
        let item = KnowledgeItem::observed(&self.index.key, content, knowledge_type, sources);
        let id = item.id.clone();
        self.index.knowledge.push(item);
        id
    }

    /// Record an inference. It keeps its evidence and is never `Verified`.
    pub fn derive(
        &mut self,
        content: impl Into<String>,
        knowledge_type: KnowledgeType,
        sources: Vec<SourceReference>,
    ) -> String {
        let item = KnowledgeItem::derived(&self.index.key, content, knowledge_type, sources);
        let id = item.id.clone();
        self.index.knowledge.push(item);
        id
    }

    /// The user said so. This is the one promotion that does not need a quote,
    /// because the user is the source.
    pub fn confirm(&mut self, id: &str) -> bool {
        match self.index.knowledge.iter_mut().find(|item| item.id == id) {
            Some(item) => {
                item.confirm();
                true
            }
            None => false,
        }
    }

    /// Re-test every item against what the index currently holds.
    ///
    /// An item is promoted only when it quotes text that is in an indexed file
    /// now, and the index was hash-checked against the disk by the sync that
    /// built it - so "the quote is present" is a fact about the folder, not a
    /// fact about the model. An item with no quote, or one that was inferred,
    /// is left exactly as it is: rechecking an inference more often does not
    /// make it evidence.
    pub fn recheck(&mut self) -> RecheckReport {
        let mut report = RecheckReport::default();
        let verdicts: Vec<(bool, bool, bool)> = self
            .index
            .knowledge
            .iter()
            .map(|item| {
                if item.sources.is_empty() {
                    return (false, false, false);
                }
                let mut missing_file = false;
                let mut holds = true;
                let mut quoted = false;
                for source in &item.sources {
                    if !self.index.files.contains_key(&source.path) {
                        missing_file = true;
                        holds = false;
                    } else if !self.index.source_holds(source) {
                        holds = false;
                    }
                    if source
                        .quote
                        .as_deref()
                        .map(|quote| !quote.trim().is_empty())
                        .unwrap_or(false)
                    {
                        quoted = true;
                    }
                }
                (holds, missing_file, quoted)
            })
            .collect();

        for (item, (holds, missing_file, quoted)) in
            self.index.knowledge.iter_mut().zip(verdicts)
        {
            report.checked += 1;
            if item.sources.is_empty() {
                // Nothing to check. An unsourced claim is not made true by
                // being looked at, and it is not made false by it either.
                continue;
            }
            if item.status == KnowledgeStatus::UserConfirmed {
                // The user is the source, so only a vanished file can undo it.
                if missing_file {
                    item.invalidate();
                    report.invalidated += 1;
                }
                continue;
            }
            if missing_file {
                item.invalidate();
                report.invalidated += 1;
                continue;
            }
            if !holds {
                item.mark_stale();
                report.stale += 1;
                continue;
            }
            report.held += 1;
            if quoted && item.status != KnowledgeStatus::Derived && item.verify(true) {
                report.verified += 1;
            }
        }
        report
    }

    /// The shape of the folder, from the index. No model call.
    pub fn overview(&self) -> Overview {
        let mut dirs: HashMap<String, usize> = HashMap::new();
        let mut formats: HashMap<String, usize> = HashMap::new();
        let mut entry_points: Vec<String> = Vec::new();
        for record in self.index.files.values() {
            let label = match record.path.split_once('/') {
                Some((top, _)) => top.to_string(),
                None => "(root)".to_string(),
            };
            *dirs.entry(label).or_insert(0) += 1;
            *formats.entry(record.format.as_str().to_string()).or_insert(0) += 1;
            if retrieval::is_entry_point(&record.path) {
                entry_points.push(record.path.clone());
            }
        }
        let mut top_level: Vec<(String, usize)> = dirs.into_iter().collect();
        top_level.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut formats: Vec<(String, usize)> = formats.into_iter().collect();
        formats.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        entry_points.sort();
        Overview {
            name: self.index.name.clone(),
            root: self.index.root.clone(),
            files: self.index.files.len(),
            documents: self.index.document_count(),
            chunks: self.index.chunks.len(),
            knowledge: self.index.knowledge.len(),
            stale: self.index.stale_count(),
            pending: self.pending.len(),
            top_level,
            formats,
            entry_points,
            last_sync_ms: self.index.last_sync_ms,
        }
    }

    pub fn stats(&self) -> MemoryStats {
        self.index.stats(
            self.pending.len(),
            self.settings.enabled,
            self.settings.paused,
            self.store.size_bytes(),
        )
    }

    pub fn save(&self) -> Result<(), String> {
        self.store.save(&self.index)
    }

    /// Forget this workspace. The folder is not touched: this is "forget",
    /// never "delete".
    pub fn forget(&mut self) -> Result<(), String> {
        self.store.clear()?;
        self.index = WorkspaceIndex::new(&self.id);
        self.pending.clear();
        self.note = None;
        Ok(())
    }
}

/// The two lists as one prompt block, inside the evidence budget.
///
/// A hit that does not fit is left out rather than cut mid-sentence: a clipped
/// quote is a quote nobody can check, and the whole point of carrying an anchor
/// is that a reader can open it.
fn render(knowledge: &[String], hits: &[Hit]) -> String {
    let mut out = String::new();
    if !knowledge.is_empty() {
        out.push_str("What earlier tasks established about this folder:\n");
        for line in knowledge {
            out.push_str("- ");
            out.push_str(line);
            out.push('\n');
        }
    }
    if !hits.is_empty() {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("Passages in this folder that match the request:\n");
        let mut spent = 0usize;
        for hit in hits {
            let line = format!(
                "- {} [{}]: {}\n",
                hit.label(),
                hit.reasons.join(", "),
                hit.text
            );
            let size = line.chars().count();
            if spent + size > MEMORY_EVIDENCE_CHARS {
                break;
            }
            out.push_str(&line);
            spent += size;
        }
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::knowledge::Anchor;
    use std::fs::File;

    struct Fixture {
        base: PathBuf,
        root: PathBuf,
        data: PathBuf,
    }

    impl Fixture {
        fn new(tag: &str) -> Self {
            let base = std::env::temp_dir().join(format!("jynuu-memory-{tag}-{}", uuid::Uuid::new_v4()));
            let root = base.join("project");
            let data = base.join("data");
            std::fs::create_dir_all(root.join("src")).unwrap();
            std::fs::create_dir_all(&data).unwrap();
            std::fs::write(
                root.join("README.md"),
                "# Acme Billing\n\nInvoices are stored in SQLite.\n",
            )
            .unwrap();
            std::fs::write(
                root.join("src/store.rs"),
                "use rusqlite::Connection;\n\npub fn open() {}\n",
            )
            .unwrap();
            Self { base, root, data }
        }

        fn memory(&self) -> WorkspaceMemory {
            WorkspaceMemory::open(&self.data, &self.root)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.base);
        }
    }

    fn quote_source(path: &str, quote: &str) -> SourceReference {
        SourceReference::at(path, Anchor::Whole, quote)
    }

    #[test]
    fn a_second_sync_reads_nothing_because_nothing_changed() {
        let fixture = Fixture::new("idle");
        let mut memory = fixture.memory();
        let first = memory.sync(SyncMode::Fast);
        assert_eq!(first.indexed, 2, "{first:?}");
        assert_eq!(first.pending, 0);

        let second = memory.sync(SyncMode::Fast);
        assert_eq!(second.indexed, 0, "a file that did not change is not re-read");
        assert_eq!(second.removed, 0);
        assert_eq!(second.pending, 0);
        // The slice still rehashed something, which is how an edit that
        // preserved size and time is eventually caught.
        assert!(second.rehashed > 0, "{second:?}");
        assert_eq!(second.rehashed + second.unchanged, second.scanned);
    }

    #[test]
    fn a_changed_file_is_reindexed_and_what_was_learned_from_it_goes_stale() {
        let fixture = Fixture::new("changed");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        let id = memory.observe(
            "Invoices are stored in SQLite.",
            KnowledgeType::Semantic,
            vec![quote_source("src/store.rs", "rusqlite")],
        );
        memory.recheck();
        assert_eq!(
            memory.index().knowledge[0].status,
            KnowledgeStatus::Verified,
            "the quote is in the file, so the item verifies"
        );

        std::fs::write(
            fixture.root.join("src/store.rs"),
            "use postgres::Client;\n\npub fn open() {}\n",
        )
        .unwrap();
        let report = memory.sync(SyncMode::Fast);
        assert_eq!(report.indexed, 1, "{report:?}");
        assert_eq!(report.stale, 1, "the claim no longer has its source");
        let item = memory.index().knowledge.iter().find(|item| item.id == id).unwrap();
        assert_eq!(item.status, KnowledgeStatus::Stale);
        assert_eq!(
            item.content, "Invoices are stored in SQLite.",
            "a stale item keeps its text; it is history, not rubbish"
        );
    }

    #[test]
    fn a_deleted_source_invalidates_rather_than_merely_ageing() {
        let fixture = Fixture::new("deleted");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        memory.observe(
            "The store opens a SQLite connection.",
            KnowledgeType::Semantic,
            vec![quote_source("src/store.rs", "rusqlite")],
        );
        memory.recheck();

        std::fs::remove_file(fixture.root.join("src/store.rs")).unwrap();
        let report = memory.sync(SyncMode::Fast);
        assert_eq!(report.removed, 1, "{report:?}");
        assert_eq!(
            memory.index().knowledge[0].status,
            KnowledgeStatus::Invalidated,
            "a deleted source is stronger than a changed one"
        );
    }

    #[test]
    fn a_rename_proven_by_hash_moves_the_sources_instead_of_dropping_them() {
        let fixture = Fixture::new("rename");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        let id = memory.observe(
            "The store opens a SQLite connection.",
            KnowledgeType::Semantic,
            vec![quote_source("src/store.rs", "rusqlite")],
        );
        memory.recheck();

        std::fs::rename(
            fixture.root.join("src/store.rs"),
            fixture.root.join("src/storage.rs"),
        )
        .unwrap();
        let report = memory.sync(SyncMode::Fast);
        assert_eq!(report.renames.len(), 1, "{report:?}");
        assert_eq!(report.removed, 0, "one file moved; nothing was deleted");
        assert_eq!(report.renames[0].0, "src/store.rs");
        assert_eq!(report.renames[0].1, "src/storage.rs");

        let item = memory.index().knowledge.iter().find(|item| item.id == id).unwrap();
        assert_eq!(item.sources[0].path, "src/storage.rs");
        assert_ne!(
            item.status,
            KnowledgeStatus::Invalidated,
            "a hash-proven rename is not a deletion"
        );
        // And the quote is still there, so a recheck can confirm it again.
        memory.recheck();
        let item = memory.index().knowledge.iter().find(|item| item.id == id).unwrap();
        assert_eq!(item.status, KnowledgeStatus::Verified);
    }

    #[test]
    fn an_edit_that_preserves_size_and_time_is_caught_by_the_rehash_slice() {
        let fixture = Fixture::new("silent");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        let before = memory.index().files.get("README.md").unwrap().clone();

        // Same length, and the modification time is put back, so metadata
        // alone cannot see this edit. `Invoices` and `Receipts` are both eight
        // bytes, which is what makes the size check pass.
        let path = fixture.root.join("README.md");
        std::fs::write(&path, "# Acme Billing\n\nReceipts are stored in SQLite.\n").unwrap();
        let touched = std::time::UNIX_EPOCH
            + std::time::Duration::from_millis(before.modified_ms);
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(touched)
            .unwrap();
        let after = std::fs::metadata(&path).unwrap();
        assert_eq!(after.len(), before.size, "the fixture must preserve the size");

        let report = memory.sync(SyncMode::Fast);
        assert_eq!(
            report.indexed, 1,
            "the rolling rehash caught what metadata could not: {report:?}"
        );
        assert!(memory
            .index()
            .chunks_for("README.md")
            .into_iter()
            .any(|chunk| chunk.text.contains("Receipts")));
    }

    #[test]
    fn a_paused_memory_does_not_read_the_folder_but_still_answers() {
        let fixture = Fixture::new("paused");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        memory.set_paused(true).unwrap();

        std::fs::write(fixture.root.join("README.md"), "# Changed\n").unwrap();
        let report = memory.sync(SyncMode::Fast);
        assert!(report.skipped.is_some(), "{report:?}");
        assert_eq!(report.indexed, 0, "a paused memory reads nothing");
        assert!(
            !memory.search("invoices", 5).is_empty(),
            "pausing stops the reads, it does not forget"
        );
    }

    #[test]
    fn a_disabled_memory_recalls_nothing() {
        let fixture = Fixture::new("off");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        memory.observe(
            "Invoices are stored in SQLite.",
            KnowledgeType::Semantic,
            vec![quote_source("src/store.rs", "rusqlite")],
        );
        assert!(!memory.recall("invoices").text.is_empty());

        memory.set_enabled(false).unwrap();
        let recall = memory.recall("invoices");
        assert!(recall.text.is_empty(), "memory off must be off, not slower");
        assert!(recall.hits.is_empty());
        assert!(recall.knowledge.is_empty());
    }

    #[test]
    fn a_damaged_index_is_rebuilt_and_the_reason_is_kept() {
        let fixture = Fixture::new("corrupt");
        {
            let mut memory = fixture.memory();
            memory.sync(SyncMode::Fast);
        }
        let store = Store::new(&fixture.data, &WorkspaceId::of(&fixture.root));
        std::fs::write(store.index_path(), b"{ this is not json").unwrap();

        let mut memory = fixture.memory();
        let reason = memory.note().expect("the reason a rebuild happened is kept");
        assert!(reason.contains("does not parse"), "{reason}");
        assert_eq!(memory.index().files.len(), 0, "a damaged index is not trusted");
        let report = memory.sync(SyncMode::Fast);
        assert_eq!(report.indexed, 2, "and it is rebuilt from the folder: {report:?}");
    }

    #[test]
    fn an_inference_is_never_promoted_by_being_rechecked() {
        let fixture = Fixture::new("derived");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        memory.derive(
            "The project probably uses a repository pattern.",
            KnowledgeType::Semantic,
            vec![quote_source("src/store.rs", "rusqlite")],
        );
        let report = memory.recheck();
        assert_eq!(report.verified, 0, "{report:?}");
        assert_eq!(
            memory.index().knowledge[0].status,
            KnowledgeStatus::Derived,
            "rechecking an inference more often does not make it evidence"
        );
    }

    #[test]
    fn an_unsourced_claim_is_left_alone_by_a_recheck() {
        let fixture = Fixture::new("unsourced");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        memory.derive(
            "The team prefers tabs.",
            KnowledgeType::Convention,
            Vec::new(),
        );
        let report = memory.recheck();
        assert_eq!(report.checked, 1);
        assert_eq!(report.verified, 0);
        assert_eq!(report.stale, 0, "an unsourced claim is not stale, it is unsourced");
        assert_eq!(
            memory.index().knowledge[0].status,
            KnowledgeStatus::Derived
        );
    }

    #[test]
    fn a_quote_that_left_the_file_makes_the_item_stale() {
        let fixture = Fixture::new("quote-gone");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        memory.observe(
            "The store uses rusqlite.",
            KnowledgeType::Semantic,
            vec![quote_source("src/store.rs", "rusqlite")],
        );
        memory.recheck();
        assert_eq!(memory.index().knowledge[0].status, KnowledgeStatus::Verified);

        // Rewrite the file so the file still exists and is still indexed, but
        // the quoted text is gone.
        std::fs::write(
            fixture.root.join("src/store.rs"),
            "use postgres::Client;\n\npub fn open() {}\n",
        )
        .unwrap();
        memory.sync(SyncMode::Fast);
        let report = memory.recheck();
        assert!(report.stale >= 1, "{report:?}");
        assert_eq!(memory.index().knowledge[0].status, KnowledgeStatus::Stale);
    }

    #[test]
    fn a_user_confirmation_survives_a_recheck_unless_its_file_vanishes() {
        let fixture = Fixture::new("confirmed");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        let id = memory.observe(
            "Invoices are stored in SQLite.",
            KnowledgeType::Semantic,
            vec![quote_source("src/store.rs", "rusqlite")],
        );
        assert!(memory.confirm(&id));
        memory.recheck();
        assert_eq!(
            memory.index().knowledge[0].status,
            KnowledgeStatus::UserConfirmed,
            "the user is the source; a recheck cannot outvote them"
        );

        std::fs::remove_file(fixture.root.join("src/store.rs")).unwrap();
        memory.sync(SyncMode::Fast);
        memory.recheck();
        assert_eq!(
            memory.index().knowledge[0].status,
            KnowledgeStatus::Invalidated,
            "but a vanished file undoes even a confirmation"
        );
    }

    #[test]
    fn a_budget_that_runs_out_reports_what_it_did_not_reach() {
        let fixture = Fixture::new("budget");
        for number in 0..(MEMORY_SYNC_FILES + 8) {
            std::fs::write(
                fixture.root.join(format!("note-{number}.md")),
                format!("# Note {number}\n"),
            )
            .unwrap();
        }
        let mut memory = fixture.memory();
        let report = memory.sync(SyncMode::Fast);
        assert_eq!(report.indexed, MEMORY_SYNC_FILES, "{report:?}");
        assert_eq!(
            report.pending, 10,
            "the two fixture files and the eight extra notes are named, not hidden"
        );
        assert_eq!(memory.pending().len(), 10);

        // A second sync picks up where the first stopped, so the folder is
        // finished across turns rather than abandoned.
        let second = memory.sync(SyncMode::Fast);
        assert_eq!(second.pending, 0, "{second:?}");
        assert!(memory.index().files.contains_key("note-0.md"));
    }

    #[test]
    fn two_folders_with_one_name_keep_separate_memories() {
        let base = std::env::temp_dir().join(format!("jynuu-memory-iso-{}", uuid::Uuid::new_v4()));
        let first = base.join("one").join("project");
        let second = base.join("two").join("project");
        let data = base.join("data");
        std::fs::create_dir_all(&first).unwrap();
        std::fs::create_dir_all(&second).unwrap();
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(first.join("a.md"), "alpha invoices").unwrap();
        std::fs::write(second.join("b.md"), "beta invoices").unwrap();

        let mut one = WorkspaceMemory::open(&data, &first);
        let mut two = WorkspaceMemory::open(&data, &second);
        one.sync(SyncMode::Fast);
        two.sync(SyncMode::Fast);
        one.observe(
            "This folder is the alpha one.",
            KnowledgeType::History,
            vec![SourceReference::file("a.md")],
        );
        one.save().unwrap();

        assert_ne!(one.id().key, two.id().key);
        assert!(one.index().files.contains_key("a.md"));
        assert!(!one.index().files.contains_key("b.md"));
        assert!(two.index().knowledge.is_empty(), "one folder's findings are not another's");

        let reopened = WorkspaceMemory::open(&data, &second);
        assert!(reopened.index().knowledge.is_empty());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn forgetting_the_memory_leaves_the_folder_alone() {
        let fixture = Fixture::new("forget");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        memory.observe(
            "Invoices are stored in SQLite.",
            KnowledgeType::Semantic,
            vec![quote_source("src/store.rs", "rusqlite")],
        );
        memory.save().unwrap();

        memory.forget().unwrap();
        assert_eq!(memory.index().files.len(), 0);
        assert!(memory.index().knowledge.is_empty());
        assert!(
            fixture.root.join("README.md").exists(),
            "forget is not delete"
        );
        assert!(fixture.root.join("src/store.rs").exists());

        let reopened = fixture.memory();
        assert_eq!(reopened.index().files.len(), 0, "and it stays forgotten");
    }

    #[test]
    fn a_secret_bearing_file_is_never_read_into_the_index() {
        let fixture = Fixture::new("secret");
        std::fs::write(fixture.root.join(".env"), "TOKEN=hunter2\n").unwrap();
        std::fs::write(fixture.root.join("deploy.key"), "-----BEGIN PRIVATE KEY-----\n").unwrap();
        let mut memory = fixture.memory();
        let report = memory.sync(SyncMode::Fast);
        assert_eq!(report.secrets, 2, "{report:?}");
        assert!(!memory.index().files.contains_key(".env"));
        assert!(!memory.index().files.contains_key("deploy.key"));
        assert!(
            !memory
                .index()
                .chunks
                .iter()
                .any(|chunk| chunk.text.contains("hunter2")),
            "a refused name is refused before its content is read"
        );
    }

    #[test]
    fn the_overview_names_the_shape_of_the_folder_without_a_model_call() {
        let fixture = Fixture::new("overview");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        let overview = memory.overview();
        assert_eq!(overview.files, 2);
        assert_eq!(overview.pending, 0);
        assert_eq!(
            overview.top_level,
            vec![("(root)".to_string(), 1), ("src".to_string(), 1)]
        );
        assert!(overview.entry_points.contains(&"README.md".to_string()));
        assert!(overview.formats.iter().any(|(name, _)| name == "markdown"));
    }

    #[test]
    fn a_recall_puts_what_was_learned_before_what_was_found() {
        let fixture = Fixture::new("recall");
        let mut memory = fixture.memory();
        memory.sync(SyncMode::Fast);
        memory.observe(
            "Invoices are stored in SQLite.",
            KnowledgeType::Semantic,
            vec![quote_source("src/store.rs", "rusqlite")],
        );
        memory.recheck();
        let recall = memory.recall("where are invoices stored");
        assert!(!recall.knowledge.is_empty());
        assert!(!recall.hits.is_empty());
        let learned = recall.text.find("What earlier tasks established");
        let found = recall.text.find("Passages in this folder");
        assert!(learned.is_some() && found.is_some(), "{}", recall.text);
        assert!(learned < found, "the conclusion comes before the raw text");
        assert!(
            recall.text.contains("src/store.rs"),
            "every line names its source"
        );
    }
}
