//! Port of OpenCode `packages/core/src/file-access.ts` (resolvePath) and
//! `packages/util/src/fs-util.ts` (windowsPath, contains, resolve, relative).

use std::path::{Component, Path, PathBuf};

/// Node `path.isAbsolute` on the current platform: on Windows a leading
/// separator (either slash) counts, even without a drive prefix.
pub fn is_absolute(value: &str) -> bool {
    if cfg!(windows) {
        let bytes = value.as_bytes();
        if bytes.first().is_some_and(|byte| *byte == b'/' || *byte == b'\\') {
            return true;
        }
        return bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && (bytes[2] == b'/' || bytes[2] == b'\\');
    }
    value.starts_with('/')
}

/// Node `path.dirname` on the current platform.
pub fn dirname(value: &str) -> String {
    let path = Path::new(value);
    if value.is_empty() {
        return ".".to_string();
    }
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_string_lossy().into_owned(),
        Some(_) => ".".to_string(),
        None => {
            if path.has_root() {
                path.to_string_lossy().into_owned()
            } else {
                ".".to_string()
            }
        }
    }
}

/// Node `path.basename(value, ext)` on the current platform.
pub fn basename(value: &str, ext: Option<&str>) -> String {
    let name = match Path::new(value).file_name() {
        Some(name) => name.to_string_lossy().into_owned(),
        None => String::new(),
    };
    match ext {
        Some(ext) if !ext.is_empty() => match name.strip_suffix(ext) {
            Some(stripped) => stripped.to_string(),
            None => name,
        },
        _ => name,
    }
}

/// The environment id of this host in OpenCode's `FileAccess.key`.
pub const LOCAL_ENVIRONMENT_ID: &str = "local";

pub fn platform_sep() -> &'static str {
    if cfg!(windows) {
        "\\"
    } else {
        "/"
    }
}

pub fn slash(value: &str) -> String {
    value.replace('\\', "/")
}

/// `FSUtil.windowsPath`: rewrite MSYS/Git-Bash drive paths into `C:/...` form
/// on Windows, leave everything else alone.
pub fn windows_path(p: &str) -> String {
    if !cfg!(windows) {
        return p.to_string();
    }
    if !p.starts_with('/') {
        return p.to_string();
    }
    for prefix in ["/cygdrive/", "/mnt/"] {
        if let Some(rest) = p.strip_prefix(prefix) {
            if let Some(drive) = single_drive(rest) {
                let after = &rest[1..];
                let tail = match after.chars().next() {
                    None => "",
                    Some('/') | Some('\\') => &after[1..],
                    Some(_) => continue,
                };
                return format!("{drive}:/{tail}");
            }
        }
    }
    // ^/([a-zA-Z]):(?:[\\/]|$)
    if let Some(rest) = p.strip_prefix('/') {
        let bytes = rest.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            let drive = (bytes[0] as char).to_ascii_uppercase();
            let after = &rest[2..];
            let tail = match after.chars().next() {
                None => "",
                Some('/') | Some('\\') => &after[1..],
                Some(_) => return p.to_string(),
            };
            return format!("{drive}:/{tail}");
        }
        // ^/([a-zA-Z])(?:\/|$)
        if let Some(drive) = single_drive(rest) {
            let after = &rest[1..];
            let tail = match after.chars().next() {
                None => "",
                Some('/') | Some('\\') => &after[1..],
                Some(_) => return p.to_string(),
            };
            return format!("{drive}:/{tail}");
        }
    }
    p.to_string()
}

fn single_drive(text: &str) -> Option<char> {
    let bytes = text.as_bytes();
    if bytes.first().is_some_and(|b| b.is_ascii_alphabetic()) {
        Some((bytes[0] as char).to_ascii_uppercase())
    } else {
        None
    }
}

/// Lexical path normalization, like `path.resolve` without touching the disk:
/// drops `.`, folds `..` against a previous normal component, keeps a root or
/// prefix in place.
pub fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                let last = out.components().next_back();
                match last {
                    Some(Component::Normal(_)) => {
                        out.pop();
                    }
                    Some(Component::RootDir) | Some(Component::Prefix(_)) => {}
                    _ => out.push(Component::ParentDir),
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// `FileAccess.resolvePath`: expand a leading `~`, normalize Windows shell
/// paths, then resolve against `directory` lexically.
pub fn resolve_path(directory: &Path, input: &str, home: Option<&Path>) -> PathBuf {
    let normalized = windows_path(input);
    let expanded = if normalized == "~" {
        home.map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("~"))
    } else if normalized.starts_with("~/") || (cfg!(windows) && normalized.starts_with("~\\")) {
        match home {
            Some(home) => home.join(&normalized[2..]),
            None => PathBuf::from(&normalized),
        }
    } else {
        PathBuf::from(&normalized)
    };
    if expanded.is_absolute() {
        lexical_normalize(&expanded)
    } else {
        lexical_normalize(&directory.join(expanded))
    }
}

fn component_eq(a: &Component<'_>, b: &Component<'_>) -> bool {
    if cfg!(windows) {
        a.as_os_str()
            .to_string_lossy()
            .eq_ignore_ascii_case(&b.as_os_str().to_string_lossy())
    } else {
        a == b
    }
}

/// `path.relative(from, to)` on normalized lexical paths.
pub fn relative_path(from: &Path, to: &Path) -> PathBuf {
    let from = lexical_normalize(from);
    let to = lexical_normalize(to);
    let from_components: Vec<Component<'_>> = from.components().collect();
    let to_components: Vec<Component<'_>> = to.components().collect();

    let rooted = |component: Option<&Component<'_>>| {
        matches!(component, Some(Component::RootDir) | Some(Component::Prefix(_)))
    };

    let mut common = 0;
    while common < from_components.len()
        && common < to_components.len()
        && component_eq(&from_components[common], &to_components[common])
    {
        common += 1;
    }

    // Different drives or roots have no relative path.
    if (rooted(from_components.first()) || rooted(to_components.first())) && common == 0 {
        return to;
    }

    let mut out = PathBuf::new();
    for component in &from_components[common..] {
        if matches!(component, Component::Normal(_)) {
            out.push("..");
        }
    }
    for component in &to_components[common..] {
        out.push(component.as_os_str());
    }
    out
}

/// `FSUtil.contains`: true when `child` is `parent` itself or lexically below
/// it.
pub fn contains(parent: &Path, child: &Path) -> bool {
    let relative = relative_path(parent, child);
    if relative.as_os_str().is_empty() {
        return true;
    }
    if relative.is_absolute() {
        return false;
    }
    !matches!(relative.components().next(), Some(Component::ParentDir))
}

/// The internal resource form: `base`-relative with forward slashes, `.` for
/// the base itself.
pub fn relative_resource(base: &Path, absolute: &Path) -> String {
    let relative = relative_path(base, absolute);
    let text = if relative.as_os_str().is_empty() {
        ".".to_string()
    } else {
        relative.to_string_lossy().into_owned()
    };
    if cfg!(windows) {
        slash(&text)
    } else {
        text
    }
}

/// `FileAccess.resolve`'s resource: relative inside the base, absolute (with
/// forward slashes on Windows) outside it.
pub fn resource(base: &Path, absolute: &Path) -> String {
    if contains(base, absolute) {
        relative_resource(base, absolute)
    } else if cfg!(windows) {
        slash(&absolute.to_string_lossy())
    } else {
        absolute.to_string_lossy().into_owned()
    }
}

/// `FileAccess.key`: length-prefixed environment id then the absolute path.
pub fn key(environment_id: &str, absolute: &Path) -> String {
    format!("{}:{}:{}", environment_id.len(), environment_id, absolute.to_string_lossy())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_normalize_folds_dots_and_parents() {
        assert_eq!(lexical_normalize(Path::new("/a/b/../c/./d")), PathBuf::from("/a/c/d"));
        assert_eq!(lexical_normalize(Path::new("/../a")), PathBuf::from("/a"));
        assert_eq!(lexical_normalize(Path::new("a/../../b")), PathBuf::from("../b"));
    }

    #[test]
    fn resolve_path_is_relative_to_the_directory() {
        let base = Path::new("/work/project");
        assert_eq!(resolve_path(base, "src/main.rs", None), PathBuf::from("/work/project/src/main.rs"));
        assert_eq!(resolve_path(base, "../other.txt", None), PathBuf::from("/work/other.txt"));
        assert_eq!(resolve_path(base, "/etc/hosts", None), PathBuf::from("/etc/hosts"));
    }

    #[test]
    fn resolve_path_expands_tilde() {
        let base = Path::new("/work/project");
        let home = Path::new("/home/user");
        assert_eq!(resolve_path(base, "~", Some(home)), PathBuf::from("/home/user"));
        assert_eq!(resolve_path(base, "~/notes.txt", Some(home)), PathBuf::from("/home/user/notes.txt"));
    }

    #[test]
    fn contains_and_relative_match_node_path() {
        assert!(contains(Path::new("/a/b"), Path::new("/a/b")));
        assert!(contains(Path::new("/a/b"), Path::new("/a/b/c/d")));
        assert!(!contains(Path::new("/a/b"), Path::new("/a/bc")));
        assert!(!contains(Path::new("/a/b"), Path::new("/a")));
        assert_eq!(relative_path(Path::new("/a/b"), Path::new("/a/b/c/d.txt")), PathBuf::from("c/d.txt"));
        assert_eq!(relative_path(Path::new("/a/b/c"), Path::new("/a/x")), PathBuf::from("../../x"));
    }

    #[test]
    fn resources_are_relative_inside_and_absolute_outside() {
        let base = Path::new("/work/project");
        assert_eq!(relative_resource(base, Path::new("/work/project/src/a.rs")), "src/a.rs");
        assert_eq!(relative_resource(base, base), ".");
        assert_eq!(resource(base, Path::new("/work/project/src/a.rs")), "src/a.rs");
        assert_eq!(resource(base, Path::new("/tmp/a.rs")), "/tmp/a.rs");
    }

    #[test]
    fn key_is_length_prefixed() {
        assert_eq!(key("local", Path::new("/a/b")), "5:local:/a/b");
    }

    #[cfg(windows)]
    #[test]
    fn windows_path_rewrites_msys_drives() {
        assert_eq!(windows_path("/c:/Users/me"), "C:/Users/me");
        assert_eq!(windows_path("/c/Users/me"), "C:/Users/me");
        assert_eq!(windows_path("/cygdrive/d/work"), "D:/work");
        assert_eq!(windows_path("/mnt/e/file"), "E:/file");
        assert_eq!(windows_path("C:/already"), "C:/already");
    }
}
