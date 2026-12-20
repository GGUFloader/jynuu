//! The models this build supports, and how a file on disk is matched to one.
//!
//! This used to be one constant for one model, and the load gate asked a
//! single question about a filename. A catalogue makes that shape wrong in
//! three places at once, so it owns all three:
//!
//! - **what may be loaded** - a file belongs to a family, and a family is what
//!   the gate accepts. The gate never grows a second `if` for a third model.
//! - **what may be downloaded** - a model is a *set of files*, because a 35B
//!   GGUF is published split across shards and llama.cpp only ever opens the
//!   first one. A downloader that knows one URL cannot fetch a split model.
//! - **how big it is** - the engine is sized to the machine before it starts,
//!   and sizing a split model from its first shard understates the weights by
//!   two thirds. `model_bytes` is the one place that adds the shards up.
//!
//! Shards are the reason `identify_model` refuses anything but the first one:
//! `...-00002-of-00002.gguf` is not a model, it is the back half of one, and
//! offering it in the picker would produce a row that fails to load.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// One file of a model. A single-file model has one of these; a split model
/// has one per shard, first shard first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile {
    pub filename: &'static str,
    pub url: &'static str,
    /// What the host publishes. Used for the progress total before a transfer
    /// answers, and to notice a body that arrived short. The host's own
    /// `Content-Length` still wins where there is one: a repo that re-cut a
    /// quant must not make this app refuse a file it downloaded correctly.
    pub bytes: u64,
}

/// A model this build will load, download and size.
#[derive(Debug, Clone, Copy)]
pub struct CatalogEntry {
    /// Stable id for the wire: the picker sends it, the downloader resolves it.
    pub id: &'static str,
    pub label: &'static str,
    pub tagline: &'static str,
    /// The GGUF's own architecture string, for a file whose header cannot be
    /// read. The header wins where it can be.
    pub arch: &'static str,
    /// The parameter count, as the file names it.
    pub size: &'static str,
    /// Lowercase substrings that make a filename a member of this family.
    pub family: &'static [&'static str],
    /// The quant labels this family is published under. The first one that
    /// appears in a filename is that file's quant; a file that names none is
    /// still the family, and is reported as the default.
    pub quants: &'static [&'static str],
    pub default_quant: &'static str,
    /// The files that make up the model, first shard first.
    pub files: &'static [ModelFile],
    /// What this family's chat template is known to read, for a file whose
    /// header cannot be walked. `None` promises nothing: an unreadable header
    /// on an unknown template must not offer a control that does nothing.
    pub known_switches: Option<(bool, bool)>,
    /// The effort tuple this family's template validates against, for a file
    /// whose header cannot be walked.
    ///
    /// This is not decoration. A value the template does not
    /// accept is a 500 from the engine, so an unreadable header must not fall
    /// back to "send whatever the app calls it". `None` promises nothing and
    /// the caller sends no effort at all.
    pub known_efforts: Option<&'static [&'static str]>,
}

/// Qwen4 35B A3B, Unsloth's dynamic Q4_K_M. It is a mixture of experts - 35B
/// of weights, about 3B of them active per token - which is why it decodes far
/// faster than its size suggests and why the *weights* are what has to fit in
/// RAM. The repo publishes it split in two, and the two shards are one model.
const QWEN_FILES: &[ModelFile] = &[
    ModelFile {
        filename: "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        bytes: 23_664_328_800,
    },
    ModelFile {
        filename: "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        bytes: 11_520_258_240,
    },
];

/// Every supported model, in the order the app prefers them: the one model
/// this build ships is first, so a machine holding it starts the same way
/// every time instead of following the folder's own order.
pub const CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        id: "qwen4-35b-a3b",
        label: "Qwen4 35B A3B",
        tagline: "Qwen4 35B A3B (mixture of experts, UD-Q4_K_M)",
        arch: "qwen4exp",
        size: "35B",
        family: &["qwen4-35b-a3b", "qwen4 35b a3b"],
        quants: &["UD-Q4_K_M"],
        default_quant: "UD-Q4_K_M",
        files: QWEN_FILES,
        // Read out of the shipped file, not assumed: its template takes
        // `reasoning_effort` and closes the think block on `enable_thinking`.
        // See the ignored `the_qwen_model` test, which walks the real header.
        known_switches: Some((true, true)),
        // The tuple is the one this file's template validates against
        // (`('xhigh', 'high', 'low', 'off')`). Sending `medium` here is a 500
        // from the engine, which is how the first tool turn died.
        known_efforts: Some(&["off", "low", "high", "xhigh"]),
    },
];

/// The supported models, in preference order.
pub fn catalog_entries() -> &'static [CatalogEntry] {
    CATALOG
}

/// The model the app starts with when nothing else is remembered or chosen.
pub fn default_entry() -> &'static CatalogEntry {
    &CATALOG[0]
}

pub fn entry_by_id(id: &str) -> Option<&'static CatalogEntry> {
    CATALOG.iter().find(|entry| entry.id == id)
}

/// The family a filename belongs to, and the quant it names.
pub fn entry_for_name(name: &str) -> Option<(&'static CatalogEntry, String)> {
    let name = name.to_ascii_lowercase();
    let entry = CATALOG
        .iter()
        .find(|entry| entry.family.iter().any(|marker| name.contains(marker)))?;
    let quant = entry
        .quants
        .iter()
        .find(|quant| name.contains(&quant.to_ascii_lowercase()))
        .map(|quant| quant.to_string())
        .unwrap_or_else(|| entry.default_quant.to_string());
    Some((entry, quant))
}

/// The family a path belongs to, if the gate would accept it.
pub fn entry_for_path(path: &Path) -> Option<&'static CatalogEntry> {
    let name = path.file_name()?.to_string_lossy().into_owned();
    entry_for_name(&name).map(|(entry, _)| entry)
}

/// Which shard a filename is, and of how many: `...-00002-of-00003.gguf` is
/// shard 2 of 3. `None` for a file that is not split.
pub fn shard_of(name: &str) -> Option<(u32, u32)> {
    let lower = name.to_ascii_lowercase();
    let stem = lower.strip_suffix(".gguf")?;
    let (left, right) = stem.rsplit_once("-of-")?;
    let total: u32 = right.parse().ok()?;
    let index: u32 = left.rsplit('-').next()?.parse().ok()?;
    (index >= 1 && total >= 1 && index <= total).then_some((index, total))
}

/// Every shard of the model a path belongs to, first shard first.
///
/// A file that is not split is its own only shard, so callers do not branch.
pub fn shard_paths(path: &Path) -> Vec<PathBuf> {
    let Some(name) = path.file_name().map(|name| name.to_string_lossy().into_owned()) else {
        return vec![path.to_path_buf()];
    };
    let Some((_, total)) = shard_of(&name) else {
        return vec![path.to_path_buf()];
    };
    let lower = name.to_ascii_lowercase();
    let Some(split) = lower.rfind("-of-") else {
        return vec![path.to_path_buf()];
    };
    let (head, tail) = (&name[..split], &name[split..]);
    let Some(cut) = head.rfind('-') else {
        return vec![path.to_path_buf()];
    };
    let stem = &head[..cut];
    (1..=total)
        .map(|index| path.with_file_name(format!("{stem}-{index:05}{tail}")))
        .collect()
}

/// How many bytes this model occupies on disk, shards included.
///
/// The engine is sized from this, so a split model measured by its first shard
/// would be started as if it were a third of its size - and the refusal that
/// protects a machine from the page file would never fire.
pub fn model_bytes(path: &Path) -> u64 {
    let total: u64 = shard_paths(path)
        .iter()
        .filter_map(|shard| std::fs::metadata(shard).ok())
        .map(|meta| meta.len())
        .sum();
    if total > 0 {
        total
    } else {
        std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0)
    }
}

/// The shards of a split model that are not on disk, by filename. `None` when
/// the model is whole, or was never split.
///
/// The engine opens the first shard and then looks for the rest, so a model
/// with one shard missing fails deep inside llama.cpp with a message about a
/// corrupt file. This is what lets the caller say which file is actually
/// absent.
pub fn missing_shards(path: &Path) -> Option<Vec<String>> {
    let shards = shard_paths(path);
    if shards.len() < 2 {
        return None;
    }
    let missing: Vec<String> = shards
        .iter()
        .filter(|shard| !shard.is_file())
        .map(|shard| {
            shard
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| shard.display().to_string())
        })
        .collect();
    (!missing.is_empty()).then_some(missing)
}

/// The path a model is loaded through: its first file, in `dir`.
pub fn entry_path(dir: &Path, entry: &CatalogEntry) -> PathBuf {
    dir.join(entry.files[0].filename)
}

/// Every file of a model, as it would sit in `dir`.
pub fn entry_files(dir: &Path, entry: &CatalogEntry) -> Vec<PathBuf> {
    entry
        .files
        .iter()
        .map(|file| dir.join(file.filename))
        .collect()
}

/// The files of a model that are not on disk yet.
pub fn missing_files(dir: &Path, entry: &CatalogEntry) -> Vec<&'static ModelFile> {
    entry
        .files
        .iter()
        .filter(|file| !dir.join(file.filename).is_file())
        .collect()
}

/// Whether every file of a model is present. A split model with one shard is
/// not a model: llama.cpp opens the first shard and then fails to find the
/// rest, which reads as a corrupt download rather than a missing file.
pub fn entry_present(dir: &Path, entry: &CatalogEntry) -> bool {
    missing_files(dir, entry).is_empty()
}

/// What the whole model weighs, as published.
pub fn entry_bytes(entry: &CatalogEntry) -> u64 {
    entry.files.iter().map(|file| file.bytes).sum()
}

/// The supported models, named for a message a person reads.
pub fn supported_labels() -> String {
    CATALOG
        .iter()
        .map(|entry| entry.label)
        .collect::<Vec<_>>()
        .join(", ")
}

/// The order the app prefers files in: catalogue order first, then the quant
/// order the family publishes, then the name so the list is stable.
pub fn preference_key(path: &Path) -> (usize, usize, String) {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default();
    let lower = name.to_ascii_lowercase();
    let Some((entry, quant)) = entry_for_name(&lower) else {
        return (usize::MAX, usize::MAX, name);
    };
    let family = CATALOG
        .iter()
        .position(|candidate| candidate.id == entry.id)
        .unwrap_or(usize::MAX);
    let quant = entry
        .quants
        .iter()
        .position(|candidate| *candidate == quant)
        .unwrap_or(usize::MAX);
    (family, quant, name)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelIdentity {
    /// The catalogue id, so a loaded model can be traced back to what the app
    /// offers rather than to a filename someone renamed.
    pub id: String,
    pub label: String,
    pub quant: String,
    pub arch: String,
}

/// Identify a supported model from its filename. Returns `None` for a file
/// this build refuses to load, which is the load gate.
///
/// Only the first shard of a split model is loadable, and only the first shard
/// is offered: the others are weights, not models.
pub fn identify_model(path: &Path) -> Option<ModelIdentity> {
    let name = path.file_name()?.to_string_lossy().to_ascii_lowercase();
    if !name.ends_with(".gguf") {
        return None;
    }
    if shard_of(&name).is_some_and(|(index, _)| index != 1) {
        return None;
    }
    let (entry, quant) = entry_for_name(&name)?;
    Some(ModelIdentity {
        id: entry.id.to_string(),
        label: entry.label.to_string(),
        quant,
        arch: entry.arch.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gate_accepts_qwen_and_names_the_quant() {
        let identity = identify_model(Path::new("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")).unwrap();
        assert_eq!(identity.quant, "UD-Q4_K_M");
        assert_eq!(identity.id, "qwen4-35b-a3b");
    }

    #[test]
    fn the_gate_rejects_a_different_model() {
        assert!(identify_model(Path::new("gemma4-12b-q4_k_m.gguf")).is_none());
        assert!(identify_model(Path::new("notes.txt")).is_none());
    }

    #[test]
    fn the_qwen_shards_are_one_model_and_only_the_first_loads() {
        let first = identify_model(Path::new("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"))
            .expect("the first shard is the model");
        assert_eq!(first.id, "qwen4-35b-a3b");
        assert_eq!(first.quant, "UD-Q4_K_M");
        assert!(
            identify_model(Path::new("Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf")).is_none(),
            "the back half of a model is not a model"
        );
    }

    #[test]
    fn a_shard_suffix_is_read_only_when_it_is_one() {
        assert_eq!(shard_of("m-00001-of-00002.gguf"), Some((1, 2)));
        assert_eq!(shard_of("M-00002-OF-00002.GGUF"), Some((2, 2)));
        assert_eq!(shard_of("Qwen4-35B-A3B-UD-Q4_K_M.gguf"), None);
        assert_eq!(shard_of("m-of-00002.gguf"), None, "no index, no shard");
        assert_eq!(shard_of("m-00003-of-00002.gguf"), None, "impossible split");
    }

    #[test]
    fn every_shard_of_a_split_model_is_named_from_the_first() {
        let first = Path::new("/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        let shards = shard_paths(first);
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0], first);
        assert_eq!(
            shards[1],
            Path::new("/models/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf")
        );
        // A file that is not split is its own only shard.
        let whole = Path::new("/models/Qwen4-35B-A3B-UD-Q4_K_M.gguf");
        assert_eq!(shard_paths(whole), vec![whole.to_path_buf()]);
    }

    #[test]
    fn a_split_model_is_sized_by_all_of_its_shards() {
        let dir = std::env::temp_dir().join(format!("jynuu-catalog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let entry = entry_by_id("qwen4-35b-a3b").unwrap();
        let files = entry_files(&dir, entry);
        std::fs::write(&files[0], vec![0u8; 1_000]).unwrap();
        assert_eq!(model_bytes(&files[0]), 1_000, "one shard on disk is one shard");
        std::fs::write(&files[1], vec![0u8; 500]).unwrap();
        assert_eq!(
            model_bytes(&files[0]),
            1_500,
            "the engine must be sized by the whole model, not by the file it opens"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_model_is_present_only_when_every_file_is() {        let dir = std::env::temp_dir().join(format!("jynuu-present-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let entry = entry_by_id("qwen4-35b-a3b").unwrap();
        assert!(!entry_present(&dir, entry));
        assert_eq!(missing_files(&dir, entry).len(), 2);

        let files = entry_files(&dir, entry);
        std::fs::write(&files[0], b"gguf").unwrap();
        assert!(!entry_present(&dir, entry), "half a model is not a model");
        assert_eq!(missing_files(&dir, entry).len(), 1);

        std::fs::write(&files[1], b"gguf").unwrap();
        assert!(entry_present(&dir, entry));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_split_model_missing_a_shard_names_the_file_that_is_absent() {
        let dir = std::env::temp_dir().join(format!("jynuu-shards-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let entry = entry_by_id("qwen4-35b-a3b").unwrap();
        let files = entry_files(&dir, entry);
        std::fs::write(&files[0], b"gguf").unwrap();

        let missing = missing_shards(&files[0]).expect("the back half is absent");
        assert_eq!(missing, vec![entry.files[1].filename.to_string()]);

        std::fs::write(&files[1], b"gguf").unwrap();
        assert!(missing_shards(&files[0]).is_none(), "a whole model has nothing missing");

        // A model that was never split is never reported as missing a shard.
        let whole = dir.join("Qwen4-35B-A3B-UD-Q4_K_M.gguf");
        std::fs::write(&whole, b"gguf").unwrap();
        assert!(missing_shards(&whole).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every entry must be reachable by the id the wire carries, and every
    /// file must be named the way its own URL names it: a download that
    /// writes `a.gguf` for a URL ending in `b.gguf` is a model nobody can load.
    #[test]
    fn every_catalog_entry_is_reachable_and_its_files_agree_with_their_urls() {
        for entry in CATALOG {
            assert!(entry_by_id(entry.id).is_some(), "{} has no id lookup", entry.id);
            assert!(!entry.files.is_empty(), "{} has no files", entry.id);
            for file in entry.files {
                assert!(
                    file.url.ends_with(file.filename),
                    "{}: {} does not end with {}",
                    entry.id,
                    file.url,
                    file.filename
                );
                assert!(file.bytes > 0, "{}: {} claims no size", entry.id, file.filename);
            }
            // The first file is what the gate must accept, or the entry can be
            // downloaded and then refused.
            let first = entry_path(Path::new("/models"), entry);
            assert!(
                identify_model(&first).is_some(),
                "{}: {} would be refused at load time",
                entry.id,
                first.display()
            );
        }
    }

    #[test]
    fn the_default_entry_is_the_model_this_build_ships() {
        assert_eq!(default_entry().id, "qwen4-35b-a3b");
        assert!(supported_labels().contains("Qwen4 35B A3B"));
    }

    /// What the real Qwen file says about itself, so the catalogue's claim
    /// about its switches is checked against the file rather than trusted.
    /// Ignored by default: it reads a 23 GB shard's header.
    #[test]
    #[ignore = "reads the real Qwen shard from ./models"]
    fn the_qwen_model() {
        let entry = entry_by_id("qwen4-35b-a3b").unwrap();
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
        let path = entry_path(&models, entry);
        if !path.is_file() {
            eprintln!("{} is not on this machine", path.display());
            return;
        }
        let header = crate::gguf::read_header(&path).expect("a GGUF header");
        let profile = crate::profile::profile_for(&path);
        eprintln!(
            "arch {:?}, size {:?}, context {:?}, blocks {:?}, effort {}, thinking switch {}",
            header.architecture,
            header.size_label,
            header.context_length,
            header.block_count,
            profile.honours_effort,
            profile.honours_thinking_switch
        );
        assert_eq!(header.architecture.as_deref(), Some(entry.arch));
        assert_eq!(profile.label, entry.label);
        assert_eq!(
            (profile.honours_effort, profile.honours_thinking_switch),
            entry.known_switches.expect("the catalogue states what it read"),
            "the catalogue must not promise a switch this template does not read"
        );
        assert_eq!(
            profile.accepted_efforts,
            entry
                .known_efforts
                .expect("the catalogue states what it read")
                .iter()
                .map(|name| name.to_string())
                .collect::<Vec<_>>(),
            "the catalogue's tuple must be the one this file's template validates \
             against - sending a value outside it is a 500, not a wrong answer"
        );
        assert_eq!(
            profile.tier,
            crate::profile::ModelTier::Large,
            "a 35B MoE is a large model whatever its active parameter count"
        );
    }
}
