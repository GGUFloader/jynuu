//! What is in the folder, before anything is read.
//!
//! A scan is metadata only: names, sizes, modification times. It is cheap enough
//! to run at the start of every turn, and it is the only thing that says which
//! files changed. Extraction is a separate, bounded step.
//!
//! Two exclusions happen here, by name, because reading the file to decide
//! would already be the mistake:
//!
//! - the app's own folders (`_backups`), build output (`target`, `dist`,
//!   `node_modules`) and version control (`.git`) are never workspace content;
//! - secret-bearing names are refused. This is a name rule, not a promise that
//!   every secret is a `.env`; `extract` also refuses a body that is a private
//!   key, because a key pasted into `notes.txt` has an ordinary name.

use super::extract::Format;
use jynuu_core::config::{MEMORY_MAX_FILES, MEMORY_MAX_FILE_BYTES};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Directories whose contents are not the project's own text.
const SKIP_DIRS: &[&str] = &[
    "_backups",
    ".jynuu",
    ".git",
    ".hg",
    ".svn",
    "target",
    "node_modules",
    "dist",
    "build",
    ".venv",
    "venv",
    "__pycache__",
    ".idea",
    ".vscode",
    ".next",
    ".cache",
    "models",
];

/// Names that carry credentials. Matching is on the whole name, a prefix for
/// `.env`, and an extension, so `deploy.key` is refused and `keyboard.md` is not.
const SECRET_NAMES: &[&str] = &[
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    "credentials",
    "credentials.json",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "secrets.yml",
    "secrets.yaml",
    "secrets.json",
    "cookies.sqlite",
    "login data",
];

const SECRET_EXTENSIONS: &[&str] = &["pem", "key", "pfx", "p12", "kdbx", "jks", "keystore", "ppk"];

/// `.env` files hold the keys; the committed examples hold only their names,
/// so the example is the one form allowed through.
const ENV_EXAMPLES: &[&str] = &[".env.example", ".env.sample", ".env.template", ".env.dist"];

pub fn is_secret_name(name: &str) -> bool {
    let lower = name.to_lowercase();
    if ENV_EXAMPLES.contains(&lower.as_str()) {
        return false;
    }
    if lower == ".env" || lower.starts_with(".env.") {
        return true;
    }
    if SECRET_NAMES.contains(&lower.as_str()) {
        return true;
    }
    lower
        .rsplit_once('.')
        .map(|(_, extension)| SECRET_EXTENSIONS.contains(&extension))
        .unwrap_or(false)
}

fn is_skipped_dir(name: &str) -> bool {
    let lower = name.to_lowercase();
    SKIP_DIRS.contains(&lower.as_str())
}

/// One file, as the scan saw it. No content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scanned {
    /// Workspace-relative, forward slashes.
    pub rel: String,
    pub size: u64,
    pub modified_ms: u64,
    pub format: Format,
}

#[derive(Debug, Clone, Default)]
pub struct Scan {
    pub files: Vec<Scanned>,
    pub secrets: Vec<String>,
    pub too_large: usize,
    pub unsupported: Vec<String>,
    /// The walk stopped at `MEMORY_MAX_FILES`; the rest is not indexed yet.
    pub capped: bool,
}

/// Every file worth knowing about, in a stable order.
///
/// Depth is bounded: a memory index of a folder is a summary of a project, and
/// a project nested forty levels deep is an accident, not a layout.
pub fn scan(root: &Path) -> Scan {
    let mut out = Scan::default();
    let walk = walkdir::WalkDir::new(root)
        .max_depth(12)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            let name = entry.file_name().to_string_lossy();
            if entry.file_type().is_dir() {
                return !is_skipped_dir(&name) && !name.starts_with('.');
            }
            true
        });

    for entry in walk.filter_map(Result::ok) {
        if !entry.file_type().is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy();
        let rel = entry
            .path()
            .strip_prefix(root)
            .unwrap_or(entry.path())
            .to_string_lossy()
            .replace('\\', "/");
        if name.starts_with('.') || is_secret_name(&name) {
            // `.gitignore` is a layout fact, not content, and a dotfile is a
            // tool's state, not the project's.
            out.secrets.push(rel);
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.len() > MEMORY_MAX_FILE_BYTES {
            out.too_large += 1;
            continue;
        }
        let format = Format::of(entry.path());
        if format == Format::Unsupported {
            out.unsupported.push(rel.clone());
            continue;
        }
        out.files.push(Scanned {
            rel,
            size: meta.len(),
            modified_ms: meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|elapsed| elapsed.as_millis() as u64)
                .unwrap_or(0),
            format,
        });
        if out.files.len() >= MEMORY_MAX_FILES {
            out.capped = true;
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-scan-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("_backups")).unwrap();
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::create_dir_all(root.join("target")).unwrap();
        std::fs::write(root.join("README.md"), "# Project").unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn one() {}").unwrap();
        std::fs::write(root.join("_backups/README.md.1.bak"), "old").unwrap();
        std::fs::write(root.join(".git/config"), "[core]").unwrap();
        std::fs::write(root.join("target/out.bin"), [0u8, 1, 2]).unwrap();
        std::fs::write(root.join(".env"), "TOKEN=secret").unwrap();
        std::fs::write(root.join("deploy.key"), "-----BEGIN PRIVATE KEY-----").unwrap();
        std::fs::write(root.join("logo.png"), [0x89, b'P', b'N', b'G']).unwrap();
        root
    }

    #[test]
    fn a_scan_lists_project_text_and_skips_the_apps_own_folders() {
        let root = fixture();
        let scan = scan(&root);
        let names: Vec<&str> = scan.files.iter().map(|file| file.rel.as_str()).collect();
        assert!(names.contains(&"README.md"));
        assert!(names.contains(&"src/lib.rs"));
        assert!(!names.iter().any(|name| name.contains("_backups")));
        assert!(!names.iter().any(|name| name.contains(".git")));
        assert!(!names.iter().any(|name| name.contains("target")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_secret_bearing_name_is_refused_before_its_content_is_read() {
        let root = fixture();
        let scan = scan(&root);
        assert!(scan.secrets.iter().any(|name| name == ".env"));
        assert!(scan.secrets.iter().any(|name| name == "deploy.key"));
        assert!(!scan.files.iter().any(|file| file.rel == ".env"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_committed_env_example_is_not_a_secret() {
        assert!(!is_secret_name(".env.example"));
        assert!(is_secret_name(".env"));
        assert!(is_secret_name(".env.local"));
        assert!(!is_secret_name("keyboard.md"));
        assert!(is_secret_name("server.pem"));
    }

    #[test]
    fn an_unsupported_binary_is_counted_and_not_read_as_text() {
        let root = fixture();
        let scan = scan(&root);
        assert!(scan.unsupported.iter().any(|name| name == "logo.png"));
        assert!(!scan.files.iter().any(|file| file.rel == "logo.png"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
