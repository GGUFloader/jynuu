//! Port of OpenCode `config/plugin/skill-scan.ts` (`SkillScan.scan`) and the
//! config-source resolution and loading in `config/plugin/skill.ts`
//! (directory and URL sources, `~/` expansion, `.claude`/`.agents`
//! compatibility roots, later-source precedence).

use super::path::{is_absolute, lexical_normalize};
use super::skill::SkillInfo;
use super::skill_file::{parse as parse_skill_file, SkillFileParseResult};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

pub const MAX_DEPTH: usize = 6;

/// `FSUtil.ignoredDirectories`.
pub const IGNORED_DIRECTORIES: &[&str] = &["node_modules", ".git", ".venv", "venv", "__pycache__"];

/// `FSUtil.ignoreGlobs` followed by `SkillScan.ignore`'s hidden globs.
pub fn ignore_globs() -> Vec<String> {
    let mut globs: Vec<String> = IGNORED_DIRECTORIES.iter().map(|name| name.to_string()).collect();
    globs.push(format!("**/{{{}}}/**", IGNORED_DIRECTORIES.join(",")));
    globs.push("**/.*".to_string());
    globs.push("**/.*/**".to_string());
    globs
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryKind {
    File,
    Directory,
    Unknown,
}

struct ScanEntry {
    name: String,
    path: PathBuf,
    kind: EntryKind,
}

fn read_children(directory: &Path) -> Vec<ScanEntry> {
    let Ok(entries) = fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut children = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || IGNORED_DIRECTORIES.contains(&name.as_str()) {
            continue;
        }
        let path = directory.join(&name);
        let (kind, is_symlink) = match entry.file_type() {
            Ok(file_type) if file_type.is_symlink() => (EntryKind::Unknown, true),
            Ok(file_type) if file_type.is_dir() => (EntryKind::Directory, false),
            Ok(file_type) if file_type.is_file() => (EntryKind::File, false),
            _ => (EntryKind::Unknown, false),
        };
        let kind = if is_symlink {
            match fs::metadata(&path) {
                Ok(metadata) if metadata.is_file() => EntryKind::File,
                Ok(metadata) if metadata.is_dir() => EntryKind::Directory,
                _ => EntryKind::Unknown,
            }
        } else {
            kind
        };
        children.push(ScanEntry { name, path, kind });
    }
    children
}

/// `SkillScan.scan`: breadth-first search up to `MAX_DEPTH`, hidden entries
/// and ignored directories skipped. A folder holding `SKILL.md` yields that
/// file and is not descended into; root-level `.md` files are yielded when
/// the root has no `SKILL.md`. Results are sorted.
pub fn scan(root: &Path) -> Vec<String> {
    let mut files: Vec<String> = Vec::new();
    let mut queue: VecDeque<(PathBuf, usize)> = VecDeque::new();
    queue.push_back((root.to_path_buf(), 0));
    while let Some((directory, depth)) = queue.pop_front() {
        let children = read_children(&directory);
        if let Some(skill) = children
            .iter()
            .find(|child| child.kind == EntryKind::File && child.name == "SKILL.md")
        {
            files.push(skill.path.to_string_lossy().into_owned());
            continue;
        }
        if depth == 0 {
            for child in &children {
                if child.kind == EntryKind::File && child.name.ends_with(".md") {
                    files.push(child.path.to_string_lossy().into_owned());
                }
            }
        }
        if depth < MAX_DEPTH {
            for child in &children {
                if child.kind == EntryKind::Directory {
                    queue.push_back((child.path.clone(), depth + 1));
                }
            }
        }
    }
    files.sort();
    files
}

/// One configured skill source (`Skill.Source`): a folder or a catalog URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkillSource {
    Directory(PathBuf),
    Url(String),
}

impl SkillSource {
    pub fn key(&self) -> String {
        match self {
            Self::Directory(path) => format!("directory:{}", path.to_string_lossy()),
            Self::Url(url) => format!("url:{url}"),
        }
    }
}

/// `ConfigSkillPlugin.resolve`: map config directory entries and the
/// `skills` list to skill sources, in order, without duplicates. Relative
/// `skills` items resolve against the location directory and `~/` against the
/// home directory.
pub fn resolve_sources(
    directories: &[PathBuf],
    skills: &[String],
    location_directory: &Path,
    home: &Path,
) -> Vec<SkillSource> {
    let mut result: Vec<SkillSource> = Vec::new();
    let mut add = |source: SkillSource| {
        if !result.contains(&source) {
            result.push(source);
        }
    };
    for directory in directories {
        add(SkillSource::Directory(lexical_normalize(&directory.join("skill"))));
        add(SkillSource::Directory(lexical_normalize(&directory.join("skills"))));
    }
    for item in skills {
        if let Ok(url) = reqwest::Url::parse(item) {
            if url.scheme() == "http" || url.scheme() == "https" {
                add(SkillSource::Url(item.clone()));
                continue;
            }
        }
        let expanded = match item.strip_prefix("~/") {
            Some(rest) => home.join(rest),
            None => PathBuf::from(item),
        };
        let expanded_text = expanded.to_string_lossy();
        let path = if is_absolute(&expanded_text) {
            lexical_normalize(&expanded)
        } else {
            lexical_normalize(&location_directory.join(expanded))
        };
        add(SkillSource::Directory(path));
    }
    result
}

/// `CompatibilityPlugin.refresh`: `.claude` and `.agents` roots contribute
/// their `skills` folder.
pub fn compatibility_directories(claude_roots: &[PathBuf], agents_roots: &[PathBuf]) -> Vec<PathBuf> {
    claude_roots
        .iter()
        .chain(agents_roots.iter())
        .map(|root| root.join("skills"))
        .collect()
}

/// The folders this app discovers skills from in a workspace: the
/// `.claude`/`.agents` compatibility roots first, then the config-style
/// `skill` and `skills` folders (which override by ID).
pub fn workspace_skill_directories(workspace: &Path) -> Vec<PathBuf> {
    vec![
        workspace.join(".claude").join("skills"),
        workspace.join(".agents").join("skills"),
        workspace.join("skill"),
        workspace.join("skills"),
    ]
}

/// `ConfigSkillPlugin.load` for one directory source: scan, read each file,
/// parse and keep the parsed skills.
pub fn load_directory_skills(directory: &Path) -> Vec<SkillInfo> {
    let directory_text = directory.to_string_lossy().into_owned();
    let mut skills = Vec::new();
    for filepath in scan(directory) {
        let Ok(content) = fs::read_to_string(&filepath) else {
            continue;
        };
        if content.is_empty() {
            continue;
        }
        if let SkillFileParseResult::Parsed(skill) = parse_skill_file(&directory_text, &filepath, &content) {
            skills.push(skill);
        }
    }
    skills
}

/// `ConfigSkillPlugin.refresh`: later sources override earlier ones by ID,
/// while the first insertion position is kept (Map.set semantics).
pub fn discover_skills(directories: &[PathBuf]) -> Vec<SkillInfo> {
    let mut order: Vec<String> = Vec::new();
    let mut by_id: HashMap<String, SkillInfo> = HashMap::new();
    for directory in directories {
        for skill in load_directory_skills(directory) {
            if !by_id.contains_key(&skill.id) {
                order.push(skill.id.clone());
            }
            by_id.insert(skill.id.clone(), skill);
        }
    }
    order.into_iter().filter_map(|id| by_id.remove(&id)).collect()
}

/// Skills available in a workspace's default skill folders.
pub fn discover_workspace_skills(workspace: &Path) -> Vec<SkillInfo> {
    discover_skills(&workspace_skill_directories(workspace))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "opencode-skill-scan-{tag}-{}-{nanos}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_skill(root: &Path, name: &str, description: &str) {
        let dir = root.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: {description}\n---\n# {name}"),
        )
        .unwrap();
    }

    #[test]
    fn scans_root_markdown_files_and_stops_at_skill_folders() {
        let root = temp_dir("scan");
        write_skill(&root, "deploy", "Deploy");
        fs::create_dir_all(root.join("deploy").join("references")).unwrap();
        fs::write(root.join("deploy").join("references").join("guide.md"), "guide").unwrap();
        fs::write(root.join("flat.md"), "flat").unwrap();
        fs::create_dir_all(root.join("nested").join("inner")).unwrap();
        write_skill(&root.join("nested"), "review", "Review");
        fs::create_dir_all(root.join("nested").join("plain")).unwrap();
        fs::write(root.join("nested").join("plain").join("note.md"), "note").unwrap();
        fs::create_dir_all(root.join(".hidden")).unwrap();
        fs::write(root.join(".hidden").join("SKILL.md"), "hidden").unwrap();
        fs::create_dir_all(root.join("node_modules").join("pkg")).unwrap();
        fs::write(root.join("node_modules").join("pkg").join("SKILL.md"), "ignored").unwrap();

        let mut expected = vec![
            root.join("deploy").join("SKILL.md"),
            root.join("flat.md"),
            root.join("nested").join("review").join("SKILL.md"),
        ];
        expected.sort();
        let expected: Vec<String> =
            expected.iter().map(|path| path.to_string_lossy().into_owned()).collect();
        assert_eq!(scan(&root), expected);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn loads_directory_skills_and_prefers_later_sources() {
        let root = temp_dir("sources");
        let first = root.join("first");
        let second = root.join("second");
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        write_skill(&first, "review", "First");
        write_skill(&second, "deploy", "Deploy");
        write_skill(&second, "review", "Second");
        fs::write(second.join("broken.md"), "---\ndescription: foo: bar\nmetadata: [\n---\n# broken").unwrap();

        let skills = discover_skills(&[first, second]);
        let ids: Vec<&str> = skills.iter().map(|skill| skill.id.as_str()).collect();
        assert_eq!(ids, vec!["review", "deploy"]);
        assert_eq!(skills[0].description.as_deref(), Some("Second"));
        assert_eq!(skills[1].description.as_deref(), Some("Deploy"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn discovers_workspace_compatibility_and_config_skill_folders() {
        let root = temp_dir("workspace");
        write_skill(&root.join(".agents").join("skills"), "review", "Compat");
        write_skill(&root.join("skills"), "review", "Config");
        write_skill(&root.join("skills"), "deploy", "Deploy");
        let skills = discover_workspace_skills(&root);
        let by_id: HashMap<&str, &SkillInfo> =
            skills.iter().map(|skill| (skill.id.as_str(), skill)).collect();
        assert_eq!(by_id["review"].description.as_deref(), Some("Config"));
        assert_eq!(by_id["deploy"].description.as_deref(), Some("Deploy"));
        assert!(by_id["review"].path.contains(&format!("{}skills", std::path::MAIN_SEPARATOR)));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn maps_config_entries_to_skill_sources_without_duplicates() {
        let location = Path::new("/project");
        let home = Path::new("/home/user");
        let sources = resolve_sources(
            &[PathBuf::from("/config/opencode")],
            &[
                "~/shared".to_string(),
                "./relative".to_string(),
                "/absolute".to_string(),
                "https://example.test/skills/".to_string(),
                "https://example.test/skills/".to_string(),
            ],
            location,
            home,
        );
        let config_skill = PathBuf::from("/config/opencode").join("skill");
        let config_skills = PathBuf::from("/config/opencode").join("skills");
        let shared = PathBuf::from("/home/user").join("shared");
        let relative = PathBuf::from("/project").join("relative");
        let absolute = PathBuf::from("/absolute");
        assert_eq!(
            sources,
            vec![
                SkillSource::Directory(lexical_normalize(&config_skill)),
                SkillSource::Directory(lexical_normalize(&config_skills)),
                SkillSource::Directory(lexical_normalize(&shared)),
                SkillSource::Directory(lexical_normalize(&relative)),
                SkillSource::Directory(lexical_normalize(&absolute)),
                SkillSource::Url("https://example.test/skills/".to_string()),
            ]
        );
        assert_eq!(
            sources[0].key(),
            format!("directory:{}", lexical_normalize(&config_skill).to_string_lossy())
        );
        assert_eq!(sources[5].key(), "url:https://example.test/skills/");
    }

    #[test]
    fn compatibility_roots_map_to_their_skills_folder() {
        let directories = compatibility_directories(
            &[PathBuf::from("/project/.claude")],
            &[PathBuf::from("/project/.agents")],
        );
        assert_eq!(
            directories,
            vec![
                PathBuf::from("/project/.claude/skills"),
                PathBuf::from("/project/.agents/skills"),
            ]
        );
        assert_eq!(
            ignore_globs(),
            vec![
                "node_modules",
                ".git",
                ".venv",
                "venv",
                "__pycache__",
                "**/{node_modules,.git,.venv,venv,__pycache__}/**",
                "**/.*",
                "**/.*/**",
            ]
        );
    }
}
