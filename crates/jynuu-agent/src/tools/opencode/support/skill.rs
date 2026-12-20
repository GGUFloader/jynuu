//! Port of OpenCode `packages/core/src/skill.ts` (the in-memory skill
//! registry, `skill://` address parsing, the model-facing output and
//! `prepare`) together with the safe-path checks from
//! `packages/core/src/skill/discovery.ts` (`isSafeSegment`,
//! `isSafeRelativePath`).
//!
//! MCP-hosted skills (`skill://` paths, lazy content and file loaders,
//! origins and resolvers) keep the same shapes here: a skill registered with
//! a virtual path is prepared without touching the disk and its files are
//! addressed as `skill://<id>/<file>`.

use super::path::{basename, dirname};
use super::skill_scan::IGNORED_DIRECTORIES;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use walkdir::WalkDir;

pub const MANIFEST: &str = "SKILL.md";
pub const MAX_PREPARED_FILES: usize = 10;

/// `Skill.Info`: one registered skill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillInfo {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub autoinvoke: Option<bool>,
    /// Absolute path of the skill's `SKILL.md` (or flat `.md`), or a
    /// `skill://<id>/...` URI for a virtual skill.
    pub path: String,
    /// The SKILL.md body. Empty for a skill whose body loads on demand.
    pub content: String,
}

/// Where a skill that didn't come from this machine came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillOrigin {
    pub server: String,
    pub version: String,
}

/// `Skill.LoadReason`: why a skill or one of its files couldn't be loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadReason {
    Unavailable { file: String, detail: String },
    Mismatch { file: String, check: MismatchCheck, detail: String },
    NotConfirmed { server: String, uri: String, detail: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MismatchCheck {
    Unlisted,
    Size,
    Digest,
    Frontmatter,
}

impl MismatchCheck {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unlisted => "unlisted",
            Self::Size => "size",
            Self::Digest => "digest",
            Self::Frontmatter => "frontmatter",
        }
    }
}

/// `Skill.LoadError`: a tagged error with the reference's message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillLoadError {
    pub skill: String,
    pub reason: LoadReason,
}

impl SkillLoadError {
    pub fn new(skill: impl Into<String>, reason: LoadReason) -> Self {
        Self { skill: skill.into(), reason }
    }

    pub fn unavailable(skill: impl Into<String>, file: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(
            skill,
            LoadReason::Unavailable { file: file.into(), detail: detail.into() },
        )
    }

    pub fn message(&self) -> String {
        match &self.reason {
            LoadReason::Unavailable { file, detail } | LoadReason::Mismatch { file, detail, .. } => {
                format!("Failed to load {file} of skill {}: {detail}", self.skill)
            }
            LoadReason::NotConfirmed { server, uri, detail } => {
                format!("MCP server \"{server}\" did not confirm {uri}: {detail}")
            }
        }
    }
}

impl fmt::Display for SkillLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for SkillLoadError {}

/// `Skill.NotFoundError` / `Skill.FileNotFoundError`, plus lazy load errors
/// from `Skill.read`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkillReadError {
    NotFound { skill: String },
    FileNotFound { skill: String, file: String },
    Load(SkillLoadError),
}

impl SkillReadError {
    pub fn tag(&self) -> &'static str {
        match self {
            Self::NotFound { .. } => "Skill.NotFoundError",
            Self::FileNotFound { .. } => "Skill.FileNotFoundError",
            Self::Load(_) => "Skill.LoadError",
        }
    }
}

impl fmt::Display for SkillReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound { skill } => write!(f, "Skill.NotFoundError: {skill}"),
            Self::FileNotFound { skill, file } => {
                write!(f, "Skill.FileNotFoundError: {skill}/{file}")
            }
            Self::Load(error) => f.write_str(&error.message()),
        }
    }
}

impl std::error::Error for SkillReadError {}

/// What the `skill` permission is checked against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillApproval {
    pub resources: Vec<String>,
    pub save: Vec<String>,
}

/// A parsed `skill://<id>/<file>` address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillAddress {
    pub id: String,
    pub file: Option<String>,
    /// The canonical form, so `skill://id/file/` can't slip past a rule for
    /// `skill://id/file`.
    pub uri: String,
}

pub fn uri(id: &str, file: Option<&str>) -> String {
    match file {
        Some(file) if !file.is_empty() => format!("skill://{id}/{file}"),
        _ => format!("skill://{id}"),
    }
}

pub fn is_uri(value: &str) -> bool {
    value.starts_with("skill://")
}

/// `Skill.locate`: where a skill's files live.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkillLocation {
    Disk { directory: String },
    Virtual,
}

pub fn locate(skill: &SkillInfo) -> SkillLocation {
    if is_uri(&skill.path) {
        SkillLocation::Virtual
    } else {
        SkillLocation::Disk { directory: dirname(&skill.path) }
    }
}

/// `SkillDiscovery.isSafeSegment`.
pub fn is_safe_segment(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value != ".."
        && !value.contains('/')
        && !value.contains('\\')
        && !value.contains('\0')
}

/// JS `decodeURIComponent`: percent-decode every escape as UTF-8; malformed
/// escapes and invalid UTF-8 fail.
fn decode_uri_component(value: &str) -> Option<String> {
    let bytes = value.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            if index + 2 >= bytes.len() {
                return None;
            }
            let high = hex_value(bytes[index + 1])?;
            let low = hex_value(bytes[index + 2])?;
            out.push((high << 4) | low);
            index += 3;
        } else {
            let ch = value[index..].chars().next()?;
            let mut buffer = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buffer).as_bytes());
            index += ch.len_utf8();
        }
    }
    String::from_utf8(out).ok()
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// `path.win32.isAbsolute` (Node's platform-independent check).
fn win32_is_absolute(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.first().is_some_and(|byte| *byte == b'/' || *byte == b'\\') {
        return true;
    }
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'/' || bytes[2] == b'\\')
}

/// `SkillDiscovery.isSafeRelativePath`.
pub fn is_safe_relative_path(value: &str) -> bool {
    value.len() > 0
        && !value.contains('\\')
        && !value.contains('\0')
        && !value.contains('?')
        && !value.contains('#')
        && reqwest::Url::parse(value).is_err()
        && !value.starts_with('/')
        && !win32_is_absolute(value)
        && value.split('/').all(|segment| {
            decode_uri_component(segment).is_some_and(|decoded| is_safe_segment(&decoded))
        })
}

/// `Skill.parseFilePath`: a safe path relative to a skill's folder.
pub fn parse_file_path(value: &str) -> Option<String> {
    if is_safe_relative_path(value) {
        Some(value.to_string())
    } else {
        None
    }
}

/// `Skill.parseAddress`.
pub fn parse_address(value: &str) -> Option<SkillAddress> {
    if !is_uri(value) {
        return None;
    }
    let trimmed = value["skill://".len()..].trim_end_matches('/');
    let slash = trimmed.find('/');
    let id = match slash {
        Some(index) => &trimmed[..index],
        None => trimmed,
    };
    if !is_safe_segment(id) {
        return None;
    }
    let Some(slash) = slash else {
        return Some(SkillAddress { id: id.to_string(), file: None, uri: uri(id, None) });
    };
    let file = parse_file_path(&trimmed[slash + 1..])?;
    let canonical = uri(id, Some(&file));
    Some(SkillAddress { id: id.to_string(), file: Some(file), uri: canonical })
}

/// JS `String.prototype.trim` also trims a BOM.
fn js_trim(value: &str) -> &str {
    value.trim_matches(|ch: char| ch.is_whitespace() || ch == '\u{feff}')
}

/// `Skill.toModelOutput`: the exact text the model sees for a loaded skill.
pub fn to_model_output(skill: &SkillInfo, files: &[String]) -> String {
    let directory = match locate(skill) {
        SkillLocation::Virtual => uri(&skill.id, None),
        SkillLocation::Disk { directory } => directory,
    };
    let mut lines: Vec<String> = vec![
        format!("<skill_content name=\"{}\">", skill.name),
        format!("# Skill: {}", skill.name),
        String::new(),
        js_trim(&skill.content).to_string(),
        String::new(),
        format!("Base directory for this skill: {directory}"),
        "Relative paths in this skill (e.g., scripts/, reference/) are relative to this base directory.".to_string(),
        "Note: file list is sampled.".to_string(),
        String::new(),
        "<skill_files>".to_string(),
    ];
    for file in files {
        lines.push(format!("<file>{file}</file>"));
    }
    lines.push("</skill_files>".to_string());
    lines.push("</skill_content>".to_string());
    lines.join("\n")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedSkill {
    pub directory: String,
    pub output: String,
}

/// `fs.scan("**/*", { cwd: directory, absolute: true, include: "file",
/// dot: true, ignore: FSUtil.ignoreGlobs })` as used by `Skill.prepare`:
/// every file under the skill folder, hidden files included, ignored
/// directories skipped, absolute paths.
fn scan_skill_folder(directory: &str) -> Vec<String> {
    let mut files = Vec::new();
    for entry in WalkDir::new(directory)
        .into_iter()
        .filter_entry(|entry| {
            entry.depth() == 0
                || !IGNORED_DIRECTORIES
                    .contains(&entry.file_name().to_string_lossy().as_ref())
        })
        .flatten()
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let absolute = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir().unwrap_or_default().join(path)
        };
        files.push(absolute.to_string_lossy().into_owned());
    }
    files
}

/// `Skill.prepare`: the base directory and model-facing output for a skill,
/// sampling at most 10 files besides `SKILL.md`.
pub fn prepare(skill: &SkillInfo, virtual_files: Option<&[String]>) -> PreparedSkill {
    match locate(skill) {
        SkillLocation::Virtual => {
            let directory = uri(&skill.id, None);
            let mut files: Vec<String> = virtual_files
                .unwrap_or(&[])
                .iter()
                .filter(|file| file.as_str() != MANIFEST)
                .cloned()
                .collect();
            files.sort();
            files.truncate(MAX_PREPARED_FILES);
            let files: Vec<String> =
                files.iter().map(|file| uri(&skill.id, Some(file))).collect();
            PreparedSkill { directory, output: to_model_output(skill, &files) }
        }
        SkillLocation::Disk { directory } => {
            let mut files = if basename(&skill.path, None) == MANIFEST {
                scan_skill_folder(&directory)
                    .into_iter()
                    .filter(|file| basename(file, None) != MANIFEST)
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            files.sort();
            files.truncate(MAX_PREPARED_FILES);
            PreparedSkill { directory, output: to_model_output(skill, &files) }
        }
    }
}

// ---- Registry --------------------------------------------------------------

/// A skill's SKILL.md body or one of its files: inline, or loaded the first
/// time it's needed.
pub type LazyContent = Arc<dyn Fn() -> Result<String, SkillLoadError> + Send + Sync>;
pub type LazyFile = Arc<dyn Fn() -> Result<SkillFileData, SkillLoadError> + Send + Sync>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkillFileData {
    Text(String),
    Bytes(Vec<u8>),
}

impl SkillFileData {
    fn into_bytes(self) -> Vec<u8> {
        match self {
            Self::Text(text) => text.into_bytes(),
            Self::Bytes(bytes) => bytes,
        }
    }
}

#[derive(Clone)]
pub enum SkillFileValue {
    Inline(SkillFileData),
    Lazy(LazyFile),
}

impl SkillFileValue {
    pub fn text(value: impl Into<String>) -> Self {
        Self::Inline(SkillFileData::Text(value.into()))
    }

    pub fn bytes(value: impl Into<Vec<u8>>) -> Self {
        Self::Inline(SkillFileData::Bytes(value.into()))
    }

    pub fn lazy(load: impl Fn() -> Result<SkillFileData, SkillLoadError> + Send + Sync + 'static) -> Self {
        Self::Lazy(Arc::new(load))
    }
}

#[derive(Clone)]
enum StoredFile {
    Inline(SkillFileData),
    Lazy(LazyFile),
}

#[derive(Clone)]
struct SkillEntry {
    info: SkillInfo,
    /// Loads the SKILL.md body on first use while `info.content` is empty.
    load: Option<LazyContent>,
    /// Virtual files besides SKILL.md, keyed by safe relative path.
    files: BTreeMap<String, StoredFile>,
    origin: Option<SkillOrigin>,
}

/// `Skill.Service`: the registry of available skills.
pub struct SkillService {
    entries: Mutex<Vec<SkillEntry>>,
}

impl Default for SkillService {
    fn default() -> Self {
        Self::new()
    }
}

impl SkillService {
    pub fn new() -> Self {
        Self { entries: Mutex::new(Vec::new()) }
    }

    /// A service with the given inline skills, in order (later entries with
    /// the same ID replace earlier ones).
    pub fn from_skills(skills: Vec<SkillInfo>) -> Self {
        let service = Self::new();
        for skill in skills {
            service.add(skill, None, None);
        }
        service
    }

    /// `editor.add` with inline content.
    pub fn add(
        &self,
        skill: SkillInfo,
        files: Option<Vec<(String, SkillFileValue)>>,
        origin: Option<SkillOrigin>,
    ) {
        self.insert(skill, None, files, origin);
    }

    /// `editor.add` with lazy content: the skill is listed with `content: ""`
    /// until its body is loaded.
    pub fn add_lazy(
        &self,
        mut skill: SkillInfo,
        load: LazyContent,
        files: Option<Vec<(String, SkillFileValue)>>,
        origin: Option<SkillOrigin>,
    ) {
        skill.content = String::new();
        self.insert(skill, Some(load), files, origin);
    }

    fn insert(
        &self,
        skill: SkillInfo,
        load: Option<LazyContent>,
        files: Option<Vec<(String, SkillFileValue)>>,
        origin: Option<SkillOrigin>,
    ) {
        // Files are named by whoever adds the skill, so unsafe paths are
        // dropped here. The map is sorted by path.
        let mut stored: BTreeMap<String, StoredFile> = BTreeMap::new();
        for (file, value) in files.unwrap_or_default() {
            let Some(parsed) = parse_file_path(&file) else {
                continue;
            };
            if parsed == MANIFEST {
                continue;
            }
            let value = match value {
                SkillFileValue::Inline(data) => StoredFile::Inline(data),
                SkillFileValue::Lazy(load) => StoredFile::Lazy(load),
            };
            stored.insert(parsed, value);
        }
        let entry = SkillEntry { info: skill.clone(), load, files: stored, origin };
        let mut entries = self.entries.lock().unwrap();
        if let Some(existing) = entries.iter_mut().find(|entry| entry.info.id == skill.id) {
            *existing = entry;
        } else {
            entries.push(entry);
        }
    }

    /// `editor.update`: mutate a skill in place; the ID cannot be changed.
    pub fn update<F: FnOnce(&mut SkillInfo)>(&self, id: &str, update: F) {
        let mut entries = self.entries.lock().unwrap();
        if let Some(entry) = entries.iter_mut().find(|entry| entry.info.id == id) {
            update(&mut entry.info);
            entry.info.id = id.to_string();
        }
    }

    pub fn remove(&self, id: &str) {
        self.entries.lock().unwrap().retain(|entry| entry.info.id != id);
    }

    pub fn get(&self, id: &str) -> Option<SkillInfo> {
        self.entries
            .lock()
            .unwrap()
            .iter()
            .find(|entry| entry.info.id == id)
            .map(|entry| entry.info.clone())
    }

    /// The skill's SKILL.md body, loaded when the skill doesn't have it
    /// inline. A missing skill reads as an empty string.
    pub fn content(&self, id: &str) -> Result<String, SkillLoadError> {
        let entry = self
            .entries
            .lock()
            .unwrap()
            .iter()
            .find(|entry| entry.info.id == id)
            .cloned();
        let Some(entry) = entry else {
            return Ok(String::new());
        };
        // A plugin can set `content` on a lazy skill, and what it set wins.
        if entry.load.is_none() || !entry.info.content.is_empty() {
            return Ok(entry.info.content);
        }
        match entry.load.as_ref().unwrap()() {
            Ok(content) => Ok(content),
            Err(error) => Err(error),
        }
    }

    /// Paths of the skill's virtual files besides SKILL.md; `None` when the
    /// skill is not registered.
    pub fn files(&self, id: &str) -> Option<Vec<String>> {
        self.entries
            .lock()
            .unwrap()
            .iter()
            .find(|entry| entry.info.id == id)
            .map(|entry| entry.files.keys().cloned().collect())
    }

    /// One file of a skill by its path relative to the skill's folder.
    /// `SKILL.md` is the body without frontmatter.
    pub fn read(&self, id: &str, file: &str) -> Result<Vec<u8>, SkillReadError> {
        let entry = self
            .entries
            .lock()
            .unwrap()
            .iter()
            .find(|entry| entry.info.id == id)
            .cloned()
            .ok_or_else(|| SkillReadError::NotFound { skill: id.to_string() })?;
        if file == MANIFEST {
            let value = self.content(id).map_err(SkillReadError::Load)?;
            return Ok(value.into_bytes());
        }
        let stored = entry
            .files
            .get(file)
            .cloned()
            .ok_or_else(|| SkillReadError::FileNotFound {
                skill: id.to_string(),
                file: file.to_string(),
            })?;
        let data = match stored {
            StoredFile::Inline(data) => data,
            StoredFile::Lazy(load) => load().map_err(SkillReadError::Load)?,
        };
        Ok(data.into_bytes())
    }

    pub fn list(&self) -> Vec<SkillInfo> {
        self.entries
            .lock()
            .unwrap()
            .iter()
            .map(|entry| entry.info.clone())
            .collect()
    }

    /// The skill with this ID. (OpenCode also consults resolvers for
    /// MCP-hosted skills; those are out of scope for this port.)
    pub fn resolve(&self, id: &str) -> Option<SkillInfo> {
        self.get(id)
    }

    /// What the `skill` permission is checked against: the ID, plus
    /// `<id>@<version>` for a skill that has a version.
    pub fn approval(&self, id: &str) -> SkillApproval {
        let origin = self
            .entries
            .lock()
            .unwrap()
            .iter()
            .find(|entry| entry.info.id == id)
            .and_then(|entry| entry.origin.clone());
        match origin {
            None => SkillApproval {
                resources: vec![id.to_string()],
                save: vec![id.to_string()],
            },
            Some(origin) => {
                let versioned = format!("{id}@{}", origin.version);
                SkillApproval {
                    resources: vec![id.to_string(), versioned.clone()],
                    save: vec![versioned],
                }
            }
        }
    }

    /// The body as the model is given it: `content`, led by where the skill
    /// came from when that isn't this machine.
    pub fn instructions(&self, id: &str) -> Result<String, SkillLoadError> {
        let body = self.content(id)?;
        let origin = self
            .entries
            .lock()
            .unwrap()
            .iter()
            .find(|entry| entry.info.id == id)
            .and_then(|entry| entry.origin.clone());
        match origin {
            None => Ok(body),
            Some(origin) => Ok(format!(
                "This skill comes from MCP server \"{}\", not from this machine.\n\n{}",
                origin.server, body
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skill(id: &str, content: &str) -> SkillInfo {
        SkillInfo {
            id: id.to_string(),
            name: id.to_string(),
            description: Some(id.to_string()),
            autoinvoke: None,
            path: format!("/skills/{id}/SKILL.md"),
            content: content.to_string(),
        }
    }

    fn file(value: &str) -> String {
        parse_file_path(value).unwrap_or_else(|| panic!("unsafe test path: {value}"))
    }

    #[test]
    fn parses_skill_uris_into_an_id_a_file_and_the_canonical_uri() {
        let address = parse_address("skill://docs:pdf/references/FORMS.md").unwrap();
        assert_eq!(address.id, "docs:pdf");
        assert_eq!(address.file.as_deref(), Some("references/FORMS.md"));
        assert_eq!(address.uri, "skill://docs:pdf/references/FORMS.md");
        assert_eq!(
            parse_address("skill://docs:pdf/references/").unwrap().uri,
            "skill://docs:pdf/references"
        );
        assert_eq!(parse_address("skill://docs:pdf/").unwrap().uri, "skill://docs:pdf");
        let folder = parse_address("skill://docs:pdf").unwrap();
        assert_eq!(folder.file, None);
        assert_eq!(folder.uri, "skill://docs:pdf");
    }

    #[test]
    fn refuses_addresses_that_are_not_safe_skill_uris() {
        for value in [
            "/skills/pdf/SKILL.md",
            "skill://",
            "skill://../x",
            "skill://pdf/../secret",
            "skill://pdf/a\\b",
        ] {
            assert!(parse_address(value).is_none(), "accepted {value:?}");
        }
    }

    #[test]
    fn accepts_paths_inside_a_skill_folder_and_nothing_else() {
        assert_eq!(file("references/FORMS.md"), "references/FORMS.md");
        for value in [
            "",
            ".",
            "../secret",
            "a/../../b",
            "%2e%2e/x",
            "a#b",
            "a?b",
            "/etc/passwd",
            "C:\\x",
            "https://x/y",
            "a\\b",
        ] {
            assert!(parse_file_path(value).is_none(), "accepted {value:?}");
        }
    }

    #[test]
    fn model_output_matches_the_reference_shape() {
        let info = SkillInfo {
            id: "effect".to_string(),
            name: "Effect".to_string(),
            description: Some("Use Effect".to_string()),
            autoinvoke: None,
            path: "/tmp/effect/SKILL.md".to_string(),
            content: "  # Effect\n\nGuidance  \n".to_string(),
        };
        let output = to_model_output(&info, &["/tmp/effect/reference.md".to_string()]);
        assert_eq!(
            output,
            [
                "<skill_content name=\"Effect\">",
                "# Skill: Effect",
                "",
                "# Effect\n\nGuidance",
                "",
                "Base directory for this skill: /tmp/effect",
                "Relative paths in this skill (e.g., scripts/, reference/) are relative to this base directory.",
                "Note: file list is sampled.",
                "",
                "<skill_files>",
                "<file>/tmp/effect/reference.md</file>",
                "</skill_files>",
                "</skill_content>",
            ]
            .join("\n")
        );
    }

    #[test]
    fn virtual_prepare_uses_skill_uris_and_samples_ten_sorted_files() {
        let info = SkillInfo {
            id: "review".to_string(),
            name: "Review".to_string(),
            description: Some("Review".to_string()),
            autoinvoke: None,
            path: "skill://review/SKILL.md".to_string(),
            content: "# review".to_string(),
        };
        let files = vec![
            "SKILL.md".to_string(),
            "references/b.md".to_string(),
            "references/a.md".to_string(),
        ];
        let prepared = prepare(&info, Some(&files));
        assert_eq!(prepared.directory, "skill://review");
        assert_eq!(
            prepared.output,
            to_model_output(
                &info,
                &[
                    "skill://review/references/a.md".to_string(),
                    "skill://review/references/b.md".to_string()
                ]
            )
        );

        let mut many: Vec<String> = (0..12).map(|index| format!("references/{index:02}.md")).collect();
        many.push("SKILL.md".to_string());
        let prepared = prepare(&info, Some(&many));
        assert!(prepared.output.contains("<file>skill://review/references/00.md</file>"));
        assert!(prepared.output.contains("<file>skill://review/references/09.md</file>"));
        assert!(!prepared.output.contains("<file>skill://review/references/10.md</file>"));
        assert!(!prepared.output.contains("SKILL.md"));
    }

    #[test]
    fn disk_prepare_scans_the_skill_folder_and_skips_ignored_directories() {
        let directory = std::env::temp_dir().join(format!(
            "opencode-skill-prepare-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(directory.join("references")).unwrap();
        std::fs::create_dir_all(directory.join("node_modules")).unwrap();
        std::fs::create_dir_all(directory.join(".hidden")).unwrap();
        std::fs::write(directory.join("SKILL.md"), "# skill").unwrap();
        std::fs::write(directory.join("reference.md"), "reference").unwrap();
        std::fs::write(directory.join("references").join("a.md"), "a").unwrap();
        std::fs::write(directory.join("node_modules").join("skip.md"), "skip").unwrap();
        std::fs::write(directory.join(".hidden").join("keep.md"), "keep").unwrap();

        let info = SkillInfo {
            id: "effect".to_string(),
            name: "Effect".to_string(),
            description: None,
            autoinvoke: None,
            path: directory.join("SKILL.md").to_string_lossy().into_owned(),
            content: "# Effect\n\nGuidance".to_string(),
        };
        let prepared = prepare(&info, None);
        let dir = directory.to_string_lossy().into_owned();
        assert_eq!(prepared.directory, dir);
        let mut expected = vec![
            directory.join(".hidden").join("keep.md").to_string_lossy().into_owned(),
            directory.join("reference.md").to_string_lossy().into_owned(),
            directory.join("references").join("a.md").to_string_lossy().into_owned(),
        ];
        expected.sort();
        assert_eq!(prepared.output, to_model_output(&info, &expected));
        assert!(!prepared.output.contains("node_modules"));
        assert!(!prepared
            .output
            .contains(&format!("<file>{}</file>", directory.join("SKILL.md").to_string_lossy())));

        // A flat skill (root .md file) never scans its folder.
        let flat = SkillInfo {
            id: "public".to_string(),
            name: "Public".to_string(),
            description: None,
            autoinvoke: None,
            path: directory.join("public.md").to_string_lossy().into_owned(),
            content: "Public".to_string(),
        };
        let prepared = prepare(&flat, None);
        assert_eq!(prepared.output, to_model_output(&flat, &[]));

        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn registers_values_with_last_write_wins_precedence() {
        let skills = SkillService::new();
        skills.add(skill("review", "# First"), None, None);
        skills.add(skill("deploy", "# Deploy"), None, None);
        skills.add(skill("review", "# Second"), None, None);
        let ids: Vec<String> = skills.list().into_iter().map(|item| item.id).collect();
        assert_eq!(ids, vec!["review", "deploy"]);
        assert_eq!(skills.get("review").unwrap().content, "# Second");
        assert!(skills.get("missing").is_none());
    }

    #[test]
    fn updates_and_removes_registered_values() {
        let skills = SkillService::new();
        skills.add(skill("review", "# Initial"), None, None);
        skills.update("review", |value| {
            value.description = Some("Updated".to_string());
            value.id = "ignored".to_string();
        });
        skills.update("missing", |_| panic!("unreachable"));
        skills.add(skill("deploy", "# Deploy"), None, None);
        skills.remove("deploy");
        let list = skills.list();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "review");
        assert_eq!(list[0].description.as_deref(), Some("Updated"));
    }

    #[test]
    fn lists_a_lazy_skill_with_empty_content_and_loads_only_what_is_asked_for() {
        let skills = SkillService::new();
        let loaded = Arc::new(Mutex::new(Vec::<String>::new()));
        let marker = loaded.clone();
        let load: LazyContent = Arc::new(move || {
            marker.lock().unwrap().push("SKILL.md".to_string());
            Ok("# remote".to_string())
        });
        let marker = loaded.clone();
        let file_load: LazyFile = Arc::new(move || {
            marker.lock().unwrap().push("references/a.md".to_string());
            Ok(SkillFileData::Text("A".to_string()))
        });
        skills.add_lazy(
            skill("remote", "ignored"),
            load,
            Some(vec![
                ("references/a.md".to_string(), SkillFileValue::Lazy(file_load)),
                ("references/b.md".to_string(), SkillFileValue::text("B")),
            ]),
            None,
        );

        assert_eq!(skills.list()[0].content, "");
        assert_eq!(
            skills.files("remote").unwrap(),
            vec!["references/a.md".to_string(), "references/b.md".to_string()]
        );
        assert!(loaded.lock().unwrap().is_empty());
        assert_eq!(skills.content("remote").unwrap(), "# remote");
        assert_eq!(
            String::from_utf8(skills.read("remote", &file("references/a.md")).unwrap()).unwrap(),
            "A"
        );
        assert_eq!(*loaded.lock().unwrap(), vec!["SKILL.md".to_string(), "references/a.md".to_string()]);
    }

    #[test]
    fn drops_unsafe_file_names_when_a_skill_is_added() {
        let skills = SkillService::new();
        let mut bundle = skill("bundle", "# bundle");
        bundle.path = uri("bundle", Some(MANIFEST));
        skills.add(
            bundle,
            Some(vec![
                ("references/a.md".to_string(), SkillFileValue::text("A")),
                ("../secret".to_string(), SkillFileValue::text("no")),
                ("/etc/passwd".to_string(), SkillFileValue::text("no")),
                ("a?b".to_string(), SkillFileValue::text("no")),
            ]),
            None,
        );
        assert_eq!(skills.files("bundle").unwrap(), vec!["references/a.md".to_string()]);
    }

    #[test]
    fn uses_content_a_plugin_sets_on_a_lazy_skill_instead_of_loading_it() {
        let skills = SkillService::new();
        let load: LazyContent = Arc::new(|| panic!("loaded"));
        skills.add_lazy(skill("remote", ""), load, None, None);
        skills.update("remote", |draft| {
            draft.content = "# Set by a plugin".to_string();
        });
        assert_eq!(skills.content("remote").unwrap(), "# Set by a plugin");
    }

    #[test]
    fn stores_virtual_skill_files_and_prepares_skill_uris() {
        let skills = SkillService::new();
        let mut virtual_skill = skill("review", "# review");
        virtual_skill.path = uri("review", Some(MANIFEST));
        skills.add(
            virtual_skill.clone(),
            Some(vec![
                ("SKILL.md".to_string(), SkillFileValue::text("ignored")),
                ("references/b.md".to_string(), SkillFileValue::text("B")),
                ("references/a.md".to_string(), SkillFileValue::text("A")),
            ]),
            None,
        );
        skills.update("review", |draft| {
            draft.description = Some("Updated".to_string());
        });

        let files = skills.files("review").unwrap();
        assert_eq!(files, vec!["references/a.md".to_string(), "references/b.md".to_string()]);
        assert_eq!(
            String::from_utf8(skills.read("review", &file("references/a.md")).unwrap()).unwrap(),
            "A"
        );
        assert_eq!(
            skills.read("review", &file("missing.md")).unwrap_err().tag(),
            "Skill.FileNotFoundError"
        );
        assert_eq!(
            skills.read("missing", &file("SKILL.md")).unwrap_err().tag(),
            "Skill.NotFoundError"
        );
        let prepared = prepare(&virtual_skill, Some(&files));
        assert_eq!(prepared.directory, "skill://review");
        assert_eq!(
            prepared.output,
            to_model_output(
                &virtual_skill,
                &[
                    "skill://review/references/a.md".to_string(),
                    "skill://review/references/b.md".to_string()
                ]
            )
        );
        skills.remove("review");
        assert!(skills.files("review").is_none());
    }

    #[test]
    fn approval_and_instructions_carry_the_origin_version() {
        let skills = SkillService::new();
        skills.add(skill("local", "# local"), None, None);
        let origin = SkillOrigin { server: "acme".to_string(), version: "sha256:abc".to_string() };
        skills.add(skill("remote", "# remote"), None, Some(origin));

        assert_eq!(
            skills.approval("local"),
            SkillApproval {
                resources: vec!["local".to_string()],
                save: vec!["local".to_string()],
            }
        );
        assert_eq!(
            skills.approval("remote"),
            SkillApproval {
                resources: vec!["remote".to_string(), "remote@sha256:abc".to_string()],
                save: vec!["remote@sha256:abc".to_string()],
            }
        );
        assert_eq!(skills.instructions("local").unwrap(), "# local");
        assert_eq!(
            skills.instructions("remote").unwrap(),
            "This skill comes from MCP server \"acme\", not from this machine.\n\n# remote"
        );
        assert_eq!(skills.instructions("missing").unwrap(), "");
    }
}
