//! A workspace's identity is its canonical location, not its name.
//!
//! Two folders called `src` are not the same workspace, and a folder that moved
//! is a different location until someone says it is the same. The key is a hash
//! of the canonical path, lowercased on Windows because that filesystem does
//! not distinguish `C:\Work` from `c:\work`; the display name is only a label.
//!
//! The key decides where the index lives. It is deliberately not a UUID stored
//! in the folder: writing an identity file into the user's project is the one
//! thing this subsystem must not do, and a folder copied to another machine
//! should not inherit the old machine's memory.

use super::now_ms;
use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceId {
    /// 16 hex characters from `path_hash` of the canonical root.
    pub key: String,
    /// The last path component, for display only.
    pub name: String,
    /// The canonical root as the index records it.
    pub root: String,
}

impl WorkspaceId {
    pub fn of(root: &Path) -> Self {
        let canonical = canonical_root(root);
        let root_text = canonical.to_string_lossy().replace('\\', "/");
        Self {
            key: path_hash(&root_text),
            name: canonical
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "workspace".to_string()),
            root: root_text,
        }
    }
}

/// The absolute form with symlinks resolved where the folder exists. A root
/// that does not exist yet is normalised lexically, so two spellings of the
/// same missing path still get one key.
pub fn canonical_root(root: &Path) -> PathBuf {
    root.canonicalize().unwrap_or_else(|_| {
        let absolute = if root.is_absolute() {
            root.to_path_buf()
        } else {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join(root)
        };
        let mut out = PathBuf::new();
        for component in absolute.components() {
            match component {
                Component::CurDir => {}
                Component::ParentDir => {
                    out.pop();
                }
                other => out.push(other.as_os_str()),
            }
        }
        out
    })
}

/// A stable 64-bit key for a path. Case-folded, because a workspace's location
/// on a case-insensitive filesystem has one identity and several spellings.
pub fn path_hash(path: &str) -> String {
    format!("{:016x}", hash_bytes(path.to_lowercase().as_bytes()))
}

/// FNV-1a, 64-bit. Chosen because it is deterministic across runs and machines
/// (unlike `DefaultHasher`, whose seed is not promised), needs no dependency,
/// and is used here for change detection where a collision is caught by the
/// size check beside it - not for security.
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// A version stamp written beside the index. A half-written or hand-edited
/// index is detected by shape, not by this value; the stamp says which build
/// wrote it, so a rebuild after a schema change is a decision and not a guess.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStamp {
    pub schema: u32,
    pub written_ms: u64,
    pub app: String,
}

impl IndexStamp {
    pub fn now(schema: u32) -> Self {
        Self {
            schema,
            written_ms: now_ms(),
            app: jynuu_core::config::APP_VERSION.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_folder_has_one_key_however_it_is_spelled() {
        let root = std::env::temp_dir().join(format!("jynuu-ws-id-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let with_dot = root.join(".");
        assert_eq!(WorkspaceId::of(&root).key, WorkspaceId::of(&with_dot).key);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn two_folders_with_one_name_do_not_share_an_identity() {
        let base = std::env::temp_dir().join(format!("jynuu-ws-two-{}", uuid::Uuid::new_v4()));
        let first = base.join("one").join("project");
        let second = base.join("two").join("project");
        std::fs::create_dir_all(&first).unwrap();
        std::fs::create_dir_all(&second).unwrap();
        let a = WorkspaceId::of(&first);
        let b = WorkspaceId::of(&second);
        assert_eq!(a.name, b.name);
        assert_ne!(a.key, b.key, "a duplicate folder name is not a duplicate workspace");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn the_hash_is_stable_across_calls() {
        assert_eq!(hash_bytes(b"loader"), hash_bytes(b"loader"));
        assert_ne!(hash_bytes(b"loader"), hash_bytes(b"loaders"));
    }
}
