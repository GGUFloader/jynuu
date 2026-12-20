//! Path resolution. Every tool goes through here, and an escape is rejected
//! before a byte is read or written.
//!
//! Two roots exist, deliberately:
//!
//! * the workspace, for every ordinary tool;
//! * a document the user named *this turn*, for `find_in_document` and
//!   `open_document`. Reach is granted by the user's words, not by the model's
//!   request, and nothing is persisted, so there is no standing grant to
//!   revoke.

use super::ToolError;
use std::path::{Component, Path, PathBuf};

pub fn resolve_workspace(root: &Path, raw: &str) -> Result<PathBuf, ToolError> {
    resolve(root, &[], raw, false)
}

/// Read and write resolve the same way.
///
/// There used to be a `resolve_for_write` beside this one, calling
/// `resolve` with the same four arguments, so the read/write distinction the
/// API implied did not exist - two names for one rule, and a second place for
/// them to drift apart. A write is not a weaker check than a read: both have to
/// stay inside the root, both have to survive a symlink, and the
/// deepest-existing-ancestor probe below already covers a file that does not
/// exist yet. Callers that write call `resolve_workspace` too.
pub fn resolve_document(
    root: &Path,
    handed_over: &[PathBuf],
    raw: &str,
) -> Result<PathBuf, ToolError> {
    resolve(root, handed_over, raw, true)
}

fn resolve(
    root: &Path,
    handed_over: &[PathBuf],
    raw: &str,
    allow_handed: bool,
) -> Result<PathBuf, ToolError> {
    let root_abs = absolute(root);
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(normalize(&root_abs));
    }
    let raw_path = Path::new(raw);
    let joined = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        root_abs.join(raw_path)
    };
    let lexical = normalize(&joined);
    let root_lexical = normalize(&root_abs);

    let in_workspace = lexical.starts_with(&root_lexical);
    let handed_match = allow_handed
        && handed_over
            .iter()
            .any(|path| normalize(path) == lexical);
    if !in_workspace && !handed_match {
        return Err(ToolError::Message(format!(
            "path escapes the workspace: {raw}"
        )));
    }

    // A lexical check is not enough on a filesystem with symlinks. Compare the
    // canonical form of the target (or its deepest existing ancestor, for a
    // file that is about to be created) against the canonical workspace.
    let root_canon = root_abs.canonicalize().unwrap_or(root_lexical.clone());
    let probe = deepest_existing(&lexical);
    if let Some(probe) = probe {
        if let Ok(canonical) = probe.canonicalize() {
            let target = if probe == lexical {
                canonical
            } else {
                let rest = lexical.strip_prefix(&probe).unwrap_or(Path::new(""));
                canonical.join(rest)
            };
            let inside = target.starts_with(&root_canon);
            let handed = allow_handed
                && handed_over.iter().any(|path| {
                    path.canonicalize()
                        .map(|handed| handed == target)
                        .unwrap_or(false)
                });
            if !inside && !handed {
                return Err(ToolError::Message(format!(
                    "path escapes the workspace: {raw}"
                )));
            }
        }
    }
    Ok(lexical)
}

pub fn absolute(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}

/// Remove `.` and resolve `..` lexically. This is the pre-canonicalization
/// check; the canonical check above is what catches symlinks.
pub fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn deepest_existing(path: &Path) -> Option<PathBuf> {
    let mut current = Some(path);
    while let Some(candidate) = current {
        if candidate.exists() {
            return Some(candidate.to_path_buf());
        }
        current = candidate.parent();
    }
    None
}

/// A workspace-relative display path with forward slashes, which is what the
/// transcript and the file tree show.
pub fn display_path(root: &Path, path: &Path) -> String {
    let root = normalize(root);
    let path = normalize(path);
    path.strip_prefix(&root)
        .unwrap_or(&path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// Keep a copy before overwriting. The backup lives in `_backups`, which the
/// mode detector skips, so the app never reads its own history back as the
/// workspace's newest file.
pub fn backup_existing(root: &Path, path: &Path) -> std::io::Result<Option<PathBuf>> {
    if !path.is_file() {
        return Ok(None);
    }
    let directory = root.join("_backups");
    std::fs::create_dir_all(&directory)?;
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "file".to_string());
    let stamp = chrono::Utc::now().format("%Y%m%d-%H%M%S%.3f");
    let target = directory.join(format!("{name}.{stamp}.bak"));
    std::fs::copy(path, &target)?;
    Ok(Some(target))
}

pub fn list_backups(root: &Path, path: &Path) -> Vec<PathBuf> {
    let name = match path.file_name() {
        Some(name) => name.to_string_lossy().to_string(),
        None => return Vec::new(),
    };
    let directory = root.join("_backups");
    let mut backups: Vec<PathBuf> = std::fs::read_dir(directory)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|candidate| {
                    candidate
                        .file_name()
                        .map(|file| {
                            let file = file.to_string_lossy();
                            file.starts_with(&format!("{name}.")) && file.ends_with(".bak")
                        })
                        .unwrap_or(false)
                })
                .collect()
        })
        .unwrap_or_default();
    backups.sort();
    backups
}

pub fn newest_backup(root: &Path, path: &Path) -> Option<PathBuf> {
    list_backups(root, path).into_iter().next_back()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-sandbox-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn a_relative_path_resolves_inside_the_workspace() {
        let root = root();
        let resolved = resolve_workspace(&root, "notes/today.md").unwrap();
        assert!(resolved.starts_with(&root));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parent_traversal_is_rejected() {
        let root = root();
        assert!(resolve_workspace(&root, "../secrets.txt").is_err());
        assert!(resolve_workspace(&root, "notes/../../secrets.txt").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_absolute_path_outside_is_rejected() {
        let root = root();
        let outside = std::env::temp_dir().join("jynuu-outside.txt");
        assert!(resolve_workspace(&root, outside.to_string_lossy().as_ref()).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_handed_over_document_is_reachable_by_its_own_path_only() {
        let root = root();
        let outside = std::env::temp_dir().join(format!(
            "jynuu-doc-{}.pdf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&outside, b"x").unwrap();
        assert!(resolve_document(&root, &[outside.clone()], outside.to_string_lossy().as_ref()).is_ok());
        assert!(resolve_document(
            &root,
            &[outside.clone()],
            outside.with_file_name("sibling.pdf").to_string_lossy().as_ref()
        )
        .is_err());
        let _ = std::fs::remove_file(&outside);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn backups_are_kept_and_listed() {
        let root = root();
        let file = root.join("NOTES.md");
        std::fs::write(&file, b"one").unwrap();
        let backup = backup_existing(&root, &file).unwrap().unwrap();
        assert!(backup.exists());
        assert_eq!(list_backups(&root, &file).len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }
}
