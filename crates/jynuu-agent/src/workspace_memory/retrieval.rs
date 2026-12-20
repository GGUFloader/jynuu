//! Finding the right chunk, and saying how it was found.
//!
//! Two methods, one ranking:
//!
//! - **exact**: a query term in the file name, the path or the text as a phrase;
//! - **lexical**: BM25 over the chunk texts, with the path as a small bonus.
//!
//! There is no embedding model and nothing here is allowed to be called
//! semantic. A hybrid that quietly used cosine similarity over hashed tokens
//! would be lexical search with a better-sounding name, and the panel would then
//! tell the user something untrue about why a source was chosen.
//!
//! A hit carries its own reason, so a decision can be checked: `exact-path`,
//! `exact-text`, `bm25`. A hit with an empty `reasons` would be a hit that
//! cannot explain itself, so every term that contributes also records how.

use super::index::WorkspaceIndex;
use super::knowledge::Anchor;
use jynuu_core::config::MEMORY_QUERY_RESULTS;

const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;
const SNIPPET_CHARS: usize = 240;

/// Files whose presence explains a project.
///
/// This is deliberately **not** a ranking signal. An earlier build added a bonus
/// for them, and it did two wrong things: it answered a query about Kubernetes
/// with the README, and it put the README above the file that actually said
/// where the invoices are - because a structural prior was being added to a
/// relevance score, where it can outrank evidence. "What is this project?" is
/// answered by `WorkspaceMemory::overview`, which names the entry points
/// outright, so the ranking stays a ranking.
const ENTRY_POINTS: &[&str] = &[
    "readme.md",
    "cargo.toml",
    "package.json",
    "pyproject.toml",
    "go.mod",
    "makefile",
    "lib.rs",
    "main.rs",
    "mod.rs",
    "index.ts",
    "index.js",
    "app.rs",
];

#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub path: String,
    pub anchor: Anchor,
    pub score: f64,
    pub text: String,
    /// Why this hit ranked where it did, one short tag per reason.
    pub reasons: Vec<&'static str>,
}

impl Hit {
    pub fn label(&self) -> String {
        format!("{} ({})", self.path, self.anchor.label())
    }
}

pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            current.extend(ch.to_lowercase());
        } else if !current.is_empty() {
            if current.chars().count() > 1 {
                tokens.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
    }
    if current.chars().count() > 1 {
        tokens.push(current);
    }
    tokens
}

/// Is this one of the files whose presence explains a project? Shared with the
/// overview, so the panel and the ranking cannot disagree about what an entry
/// point is.
pub fn is_entry_point(path: &str) -> bool {
    let lower = path.to_lowercase();
    lower
        .rsplit('/')
        .next()
        .map(|name| ENTRY_POINTS.contains(&name))
        .unwrap_or(false)
}

/// The passage around the query, capped so a hit is readable in a panel.
///
/// The search runs in character space on purpose. Lowercasing can change a
/// character's byte length - `İ` is two bytes and lowercases to three - so a
/// byte offset found in a lowercased copy is not a byte offset into the
/// original, and slicing `text` with it panics on the first such file. Chunk
/// text is bounded by `MEMORY_CHUNK_CHARS`, so the windowed scan is cheap.
fn snippet(text: &str, needle: &str) -> String {
    let start = if needle.is_empty() {
        0
    } else {
        let chars: Vec<char> = text.chars().collect();
        let wanted: Vec<char> = needle.chars().collect();
        let at = chars
            .windows(wanted.len())
            .position(|window| {
                window
                    .iter()
                    .zip(&wanted)
                    .all(|(found, want)| found.to_lowercase().eq(want.to_lowercase()))
            })
            .unwrap_or(0);
        at.saturating_sub(SNIPPET_CHARS / 3)
    };
    text.chars()
        .skip(start)
        .take(SNIPPET_CHARS)
        .collect::<String>()
        .trim()
        .to_string()
}

/// Rank the chunks against the query. Deterministic: same index and query give
/// the same order, ties broken by path and anchor.
pub fn search(index: &WorkspaceIndex, query: &str, limit: usize) -> Vec<Hit> {
    let limit = limit.clamp(1, MEMORY_QUERY_RESULTS);
    let terms = tokenize(query);
    if terms.is_empty() || index.chunks.is_empty() {
        return Vec::new();
    }
    let unique: Vec<&str> = {
        let mut seen = std::collections::HashSet::new();
        terms
            .iter()
            .filter(|term| seen.insert(term.as_str()))
            .map(|term| term.as_str())
            .collect()
    };
    let phrase = query.trim().to_lowercase();
    let total = index.chunks.len() as f64;

    // Tokenize every chunk once. Counting document frequency inside the
    // per-chunk loop re-tokenized the whole index once per term per chunk,
    // which is quadratic in the chunk count and unusable on a real project.
    let tokenized: Vec<Vec<String>> = index
        .chunks
        .iter()
        .map(|chunk| tokenize(&chunk.text))
        .collect();
    let lengths: Vec<usize> = tokenized.iter().map(|words| words.len()).collect();
    let average = (lengths.iter().sum::<usize>() as f64 / total).max(1.0);

    let mut document_frequency: std::collections::HashMap<&str, f64> =
        std::collections::HashMap::new();
    for term in &unique {
        let df = tokenized
            .iter()
            .filter(|words| words.iter().any(|word| word == term))
            .count() as f64;
        document_frequency.insert(term, df);
    }

    let mut hits: Vec<Hit> = Vec::new();
    for (position, chunk) in index.chunks.iter().enumerate() {
        let words = &tokenized[position];
        let path_words = tokenize(&chunk.path);
        let mut score = 0.0;
        let mut reasons: Vec<&'static str> = Vec::new();
        for term in unique.iter().copied() {
            let frequency = words.iter().filter(|word| word.as_str() == term).count() as f64;
            if frequency > 0.0 {
                let df = document_frequency.get(term).copied().unwrap_or(0.0);
                let idf = ((total - df + 0.5) / (df + 0.5) + 1.0).ln();
                let denom = frequency
                    + BM25_K1 * (1.0 - BM25_B + BM25_B * lengths[position] as f64 / average);
                score += idf * (frequency * (BM25_K1 + 1.0)) / denom;
                // A hit that cannot say why it was chosen is a hit nobody can
                // check, which is the failure this module exists to avoid.
                if !reasons.contains(&"bm25") {
                    reasons.push("bm25");
                }
            }
            if path_words.iter().any(|word| word.as_str() == term) {
                score += 2.5;
                if !reasons.contains(&"exact-path") {
                    reasons.push("exact-path");
                }
            }
        }
        if !phrase.is_empty() && chunk.text.to_lowercase().contains(&phrase) {
            score += 4.0;
            reasons.push("exact-text");
        }
        if !phrase.is_empty() && chunk.path.to_lowercase().contains(&phrase) {
            score += 6.0;
            if !reasons.contains(&"exact-path") {
                reasons.push("exact-path");
            }
        }
        if score > 0.0 {
            hits.push(Hit {
                path: chunk.path.clone(),
                anchor: chunk.anchor.clone(),
                score,
                text: snippet(&chunk.text, &phrase),
                reasons,
            });
        }
    }
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.anchor.label().cmp(&b.anchor.label()))
    });
    let mut seen = std::collections::HashSet::new();
    hits.retain(|hit| seen.insert((hit.path.clone(), hit.anchor.clone())));
    hits.truncate(limit);
    hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace_memory::extract::Format;
    use crate::workspace_memory::identity::WorkspaceId;
    use crate::workspace_memory::index::FileRecord;
    use crate::workspace_memory::{now_ms, Segment};

    fn index() -> WorkspaceIndex {
        let id = WorkspaceId {
            key: "k".into(),
            name: "project".into(),
            root: "C:/project".into(),
        };
        let mut index = WorkspaceIndex::new(&id);
        let mut add = |path: &str, lines: &[(u32, u32, &str)]| {
            let segments = lines
                .iter()
                .map(|(start, end, text)| Segment {
                    anchor: Anchor::Lines { start: *start, end: *end },
                    text: (*text).into(),
                })
                .collect();
            index.insert_file(
                FileRecord {
                    path: path.into(),
                    size: 1,
                    modified_ms: 1,
                    hash: 1,
                    format: Format::Markdown,
                    chunks: lines.len(),
                    indexed_ms: now_ms(),
                    note: None,
                },
                segments,
            );
        };
        add(
            "README.md",
            &[
                (1, 4, "Acme Billing Service. It stores invoices in SQLite and exports reports."),
                (5, 9, "Run the service with cargo run. The migration lives in migrations/."),
            ],
        );
        add(
            "src/store.rs",
            &[(1, 20, "The SQLite connection is opened here. Schema definitions for invoices.")],
        );
        add(
            "docs/notes.md",
            &[(1, 3, "Lunch options near the office. Nothing technical at all.")],
        );
        index
    }

    #[test]
    fn an_exact_path_match_is_found_and_says_why() {
        let hits = search(&index(), "src/store.rs", 5);
        assert_eq!(hits[0].path, "src/store.rs");
        assert!(hits[0].reasons.contains(&"exact-path"));
    }

    #[test]
    fn lexical_search_ranks_the_file_that_answers_the_question() {
        let hits = search(&index(), "where are invoices stored", 5);
        assert!(hits.len() >= 2);
        assert_eq!(hits[0].path, "src/store.rs");
        assert!(hits.iter().all(|hit| hit.path != "docs/notes.md"));
    }

    #[test]
    fn a_query_nothing_mentions_returns_nothing_rather_than_the_best_of_a_bad_set() {
        assert!(search(&index(), "kubernetes helm chart", 5).is_empty());
    }

    #[test]
    fn a_hit_carries_its_anchor_and_a_snippet_from_the_source() {
        let hits = search(&index(), "sqlite", 5);
        let hit = hits
            .iter()
            .find(|hit| hit.path == "src/store.rs")
            .expect("the store chunk mentions SQLite");
        assert_eq!(hit.anchor, Anchor::Lines { start: 1, end: 20 });
        assert!(hit.text.contains("SQLite"));
        assert!(hit.label().contains("src/store.rs"));
    }

    #[test]
    fn a_snippet_survives_text_whose_lowercase_is_longer_than_itself() {
        // `İ` is two bytes and lowercases to three, so a byte offset found in a
        // lowercased copy drifts one byte per character and eventually lands
        // inside a multi-byte character. Sixty-one of them put the drift at 61,
        // which is not a boundary in the run of three-byte characters after the
        // match. The old byte-offset slice panicked here; the fix cannot.
        let id = WorkspaceId { key: "k".into(), name: "project".into(), root: "C:/project".into() };
        let mut index = WorkspaceIndex::new(&id);
        let text = format!("{} invoices {}", "İ".repeat(61), "中".repeat(40));
        index.insert_file(
            FileRecord {
                path: "tr/notes.md".into(),
                size: 1,
                modified_ms: 1,
                hash: 1,
                format: Format::Markdown,
                chunks: 1,
                indexed_ms: now_ms(),
                note: None,
            },
            vec![Segment { anchor: Anchor::Whole, text }],
        );
        let hits = search(&index, "invoices", 5);
        let hit = hits.first().expect("the chunk says invoices");
        assert_eq!(hit.path, "tr/notes.md");
        assert!(hit.text.contains("invoices"), "{}", hit.text);
    }

    #[test]
    fn every_hit_says_why_it_was_chosen() {
        // A hit with no reason is a hit nobody can check, and checking is the
        // whole point of carrying an anchor and a tag.
        for query in ["invoices", "sqlite", "where are invoices stored", "src/store.rs"] {
            let hits = search(&index(), query, 5);
            assert!(!hits.is_empty(), "{query} should match something");
            for hit in &hits {
                assert!(
                    !hit.reasons.is_empty(),
                    "{query} produced a hit with no reason: {hit:?}"
                );
            }
        }
        // And a pure lexical match names the method rather than staying silent.
        let hits = search(&index(), "invoices", 5);
        assert!(hits.iter().any(|hit| hit.reasons.contains(&"bm25")));
    }

    #[test]
    fn the_ranking_is_stable_for_the_same_index() {
        let index = index();
        let first = search(&index, "invoices", 5);
        let second = search(&index, "invoices", 5);
        assert_eq!(first, second);
    }
}
