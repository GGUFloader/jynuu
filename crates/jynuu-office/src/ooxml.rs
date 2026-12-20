//! The container every OOXML file shares: a zip of parts, plus the two things
//! that make those parts a document rather than a folder of XML.
//!
//! `[Content_Types].xml` declares what each part *is*; the `_rels` files are the
//! edges between them. The writer for each format knows its own vocabulary;
//! nothing about the container is format-specific.
//!
//! `problems()` is the reader's half, and it is the same check a viewer makes
//! before it offers to repair a file: every part declared, every relationship
//! resolving, every XML part well-formed. A deck that opens with a repair
//! prompt reads as a broken feature rather than an error message, so the tools
//! run this on what they just wrote and refuse to keep a damaged file.

use std::collections::BTreeMap;
use std::io::{Cursor, Read, Write};
use std::path::Path;

pub const CT_RELS: &str = "application/vnd.openxmlformats-package.relationships+xml";
const REL_NS: &str = "http://schemas.openxmlformats.org/package/2006/relationships";

pub struct Package {
    entries: Vec<(String, Vec<u8>)>,
    overrides: Vec<(String, String)>,
    defaults: BTreeMap<String, String>,
}

impl Default for Package {
    fn default() -> Self {
        Self::new()
    }
}

impl Package {
    pub fn new() -> Self {
        let mut defaults = BTreeMap::new();
        defaults.insert("rels".to_string(), CT_RELS.to_string());
        defaults.insert(
            "xml".to_string(),
            "application/xml".to_string(),
        );
        Self { entries: Vec::new(), overrides: Vec::new(), defaults }
    }

    /// A Default entry for an extension (png, jpeg, ...).
    pub fn default_type(&mut self, extension: &str, content_type: &str) {
        self.defaults
            .insert(extension.to_ascii_lowercase(), content_type.to_string());
    }

    /// Add a part and declare it in `[Content_Types].xml`.
    pub fn add_part(&mut self, name: &str, content_type: &str, data: impl Into<Vec<u8>>) {
        self.overrides.push((name.to_string(), content_type.to_string()));
        self.entries.push((name.to_string(), data.into()));
    }

    /// Add a part with no content-type override; for relationships parts, whose
    /// type the `rels` default already declares.
    pub fn add_raw_part(&mut self, name: &str, data: impl Into<Vec<u8>>) {
        self.entries.push((name.to_string(), data.into()));
    }

    /// Add a relationships part. Its content type is always the same.
    pub fn add_rels(&mut self, part: &str, relationships: &[(String, String, String)]) {
        let name = rels_for_part(part);
        let mut xml = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n");
        xml.push_str(&format!("<Relationships xmlns=\"{REL_NS}\">"));
        for (id, rel_type, target) in relationships {
            xml.push_str(&format!(
                "<Relationship Id=\"{}\" Type=\"{}\" Target=\"{}\"/>",
                escape(id),
                escape(rel_type),
                escape(target)
            ));
        }
        xml.push_str("</Relationships>");
        self.entries.push((name, xml.into_bytes()));
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|(entry, _)| entry == name)
    }

    fn content_types(&self) -> String {
        let mut xml = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n");
        xml.push_str(
            "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">",
        );
        for (extension, content_type) in &self.defaults {
            xml.push_str(&format!(
                "<Default Extension=\"{}\" ContentType=\"{}\"/>",
                escape(extension),
                escape(content_type)
            ));
        }
        for (name, content_type) in &self.overrides {
            xml.push_str(&format!(
                "<Override PartName=\"/{}\" ContentType=\"{}\"/>",
                escape(name),
                escape(content_type)
            ));
        }
        xml.push_str("</Types>");
        xml
    }

    pub fn build_bytes(&self) -> Result<Vec<u8>, String> {
        let mut buffer = Cursor::new(Vec::new());
        {
            let mut zip = zip::ZipWriter::new(&mut buffer);
            let options = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            let mut write = |name: &str, data: &[u8]| -> Result<(), String> {
                zip.start_file(name, options).map_err(|e| e.to_string())?;
                zip.write_all(data).map_err(|e| e.to_string())
            };
            write("[Content_Types].xml", self.content_types().as_bytes())?;
            for (name, data) in &self.entries {
                write(name, data)?;
            }
            zip.finish().map_err(|e| e.to_string())?;
        }
        Ok(buffer.into_inner())
    }

    pub fn write(&self, path: &Path) -> Result<(), String> {
        let bytes = self.build_bytes()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, bytes).map_err(|e| e.to_string())
    }
}

/// `word/document.xml` -> `word/_rels/document.xml.rels`; the package's own
/// rels are `_rels/.rels`.
pub fn rels_for_part(part: &str) -> String {
    if part.is_empty() {
        return "_rels/.rels".to_string();
    }
    match part.rfind('/') {
        Some(at) => format!("{}/_rels/{}.rels", &part[..at], &part[at + 1..]),
        None => format!("_rels/{part}.rels"),
    }
}

/// `ppt/slides/_rels/slide1.xml.rels` -> `ppt/slides/slide1.xml`.
pub fn part_for_rels(rels_name: &str) -> String {
    if rels_name == "_rels/.rels" {
        return String::new();
    }
    let marker = "/_rels/";
    match rels_name.rfind(marker) {
        Some(at) => {
            let folder = &rels_name[..at];
            let file = &rels_name[at + marker.len()..];
            format!("{}/{}", folder, file.trim_end_matches(".rels"))
        }
        None => rels_name.trim_end_matches(".rels").to_string(),
    }
}

pub fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// A relative relationship target, resolved against the source part's folder.
/// External targets (a hyperlink's URL) come back as written.
pub fn resolve_target(source_part: &str, target: &str) -> String {
    if target.starts_with("http://")
        || target.starts_with("https://")
        || target.starts_with("mailto:")
        || target.starts_with('#')
        || target.starts_with('/')
    {
        return target.to_string();
    }
    let base = match source_part.rfind('/') {
        Some(at) => &source_part[..at],
        None => "",
    };
    let joined = if base.is_empty() {
        target.to_string()
    } else {
        format!("{base}/{target}")
    };
    let mut parts: Vec<&str> = Vec::new();
    for segment in joined.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

/// One attribute's value, matched on the whole name: `id` is not `r:id` and not
/// the tail of `sheetId`, so a caller that asks for the wrong spelling gets
/// nothing rather than a neighbouring attribute's value.
fn attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let bytes = tag.as_bytes();
    let mut from = 0;
    while let Some(found) = tag[from..].find(name) {
        let start = from + found;
        from = start + name.len();
        let begins = start == 0
            || matches!(bytes[start - 1], b' ' | b'\t' | b'\r' | b'\n' | b'<' | b'/');
        if !begins {
            continue;
        }
        let Some(value) = tag[from..].trim_start().strip_prefix('=') else {
            continue;
        };
        let value = value.trim_start();
        let Some(quote) = value.chars().next().filter(|c| *c == '"' || *c == '\'') else {
            continue;
        };
        let body = &value[1..];
        return body.find(quote).map(|end| &body[..end]);
    }
    None
}

fn unescape(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn tags<'a>(xml: &'a str, name: &str) -> Vec<&'a str> {
    let mut found = Vec::new();
    let mut rest = xml;
    let open = format!("<{name}");
    while let Some(at) = rest.find(&open) {
        let tail = &rest[at..];
        let end = tail.find('>').map(|e| e + 1).unwrap_or(tail.len());
        found.push(&tail[..end]);
        rest = &tail[end..];
    }
    found
}

/// Namespaces a part uses without declaring them. A viewer that resolves
/// prefixes — every viewer does — treats the part as damaged, so a writer that
/// emits `<drawing r:id="…"/>` on a root with no `xmlns:r` fails here.
fn undeclared_prefixes(text: &str) -> Vec<String> {
    let mut reader = quick_xml::Reader::from_str(text);
    let mut scopes: Vec<Vec<String>> = vec![Vec::new()];
    let mut missing: Vec<String> = Vec::new();
    loop {
        match reader.read_event() {
            Ok(quick_xml::events::Event::Eof) => return missing,
            Ok(quick_xml::events::Event::Start(tag)) => {
                let mut declared = Vec::new();
                for attribute in tag.attributes().flatten() {
                    let key = String::from_utf8_lossy(attribute.key.as_ref()).to_string();
                    if let Some(prefix) = key.strip_prefix("xmlns:") {
                        declared.push(prefix.to_string());
                    }
                }
                for name in std::iter::once(String::from_utf8_lossy(tag.name().as_ref()).to_string())
                    .chain(tag.attributes().flatten().map(|attribute| {
                        String::from_utf8_lossy(attribute.key.as_ref()).to_string()
                    }))
                {
                    let Some((prefix, _)) = name.split_once(':') else {
                        continue;
                    };
                    if prefix == "xml" || prefix == "xmlns" {
                        continue;
                    }
                    let known = declared.iter().any(|d| d == prefix)
                        || scopes.iter().flatten().any(|d| d == prefix);
                    if !known && !missing.iter().any(|m| m == prefix) {
                        missing.push(prefix.to_string());
                    }
                }
                scopes.push(declared);
            }
            Ok(quick_xml::events::Event::Empty(tag)) => {
                let mut declared = Vec::new();
                for attribute in tag.attributes().flatten() {
                    let key = String::from_utf8_lossy(attribute.key.as_ref()).to_string();
                    if let Some(prefix) = key.strip_prefix("xmlns:") {
                        declared.push(prefix.to_string());
                    }
                }
                for name in std::iter::once(String::from_utf8_lossy(tag.name().as_ref()).to_string())
                    .chain(tag.attributes().flatten().map(|attribute| {
                        String::from_utf8_lossy(attribute.key.as_ref()).to_string()
                    }))
                {
                    let Some((prefix, _)) = name.split_once(':') else {
                        continue;
                    };
                    if prefix == "xml" || prefix == "xmlns" {
                        continue;
                    }
                    let known = declared.iter().any(|d| d == prefix)
                        || scopes.iter().flatten().any(|d| d == prefix);
                    if !known && !missing.iter().any(|m| m == prefix) {
                        missing.push(prefix.to_string());
                    }
                }
            }
            Ok(quick_xml::events::Event::End(_)) => {
                scopes.pop();
            }
            Ok(_) => {}
            Err(_) => return missing,
        }
    }
}

fn xml_well_formed(text: &str) -> Result<(), String> {
    let mut reader = quick_xml::Reader::from_str(text);
    loop {
        match reader.read_event() {
            Ok(quick_xml::events::Event::Eof) => return Ok(()),
            Ok(_) => {}
            Err(error) => return Err(error.to_string()),
        }
    }
}

/// Everything about `path` that would make a viewer offer a repair. Empty means
/// the container is self-consistent.
pub fn problems(path: &Path) -> Vec<String> {
    let mut problems = Vec::new();
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) => return vec![format!("cannot open {}: {error}", path.display())],
    };
    let mut archive = match zip::ZipArchive::new(file) {
        Ok(archive) => archive,
        Err(error) => return vec![format!("{} is not a zip package: {error}", path.display())],
    };
    let mut parts: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for index in 0..archive.len() {
        let mut entry = match archive.by_index(index) {
            Ok(entry) => entry,
            Err(error) => return vec![format!("unreadable zip entry: {error}")],
        };
        if entry.name().ends_with('/') {
            continue;
        }
        let mut data = Vec::new();
        if let Err(error) = entry.read_to_end(&mut data) {
            return vec![format!("{} is truncated: {error}", path.display())];
        }
        parts.insert(entry.name().to_string(), data);
    }
    let Some(types) = parts.get("[Content_Types].xml") else {
        return vec!["no [Content_Types].xml: not an OOXML package".to_string()];
    };
    let types_text = String::from_utf8_lossy(types).to_string();
    if let Err(error) = xml_well_formed(&types_text) {
        problems.push(format!("[Content_Types].xml is not well-formed XML: {error}"));
    }
    let defaults: Vec<String> = tags(&types_text, "Default")
        .iter()
        .filter_map(|tag| attr(tag, "Extension").map(|ext| unescape(ext).to_ascii_lowercase()))
        .collect();
    let overrides: Vec<String> = tags(&types_text, "Override")
        .iter()
        .filter_map(|tag| {
            attr(tag, "PartName").map(|name| unescape(name).trim_start_matches('/').to_string())
        })
        .collect();
    for name in parts.keys() {
        if name == "[Content_Types].xml" {
            continue;
        }
        if overrides.iter().any(|part| part == name) {
            continue;
        }
        let extension = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
        if defaults.iter().any(|ext| *ext == extension) {
            continue;
        }
        problems.push(format!("{name} is in the package but declared nowhere"));
    }
    for (name, data) in &parts {
        if !name.ends_with(".xml") {
            continue;
        }
        let text = String::from_utf8_lossy(data);
        if let Err(error) = xml_well_formed(&text) {
            problems.push(format!("{name} is not well-formed XML: {error}"));
            continue;
        }
        for prefix in undeclared_prefixes(&text) {
            problems.push(format!(
                "{name} uses the {prefix}: prefix without declaring xmlns:{prefix}"
            ));
        }
    }
    for (name, data) in &parts {
        if !name.ends_with(".rels") {
            continue;
        }
        let source = part_for_rels(name);
        let text = String::from_utf8_lossy(data);
        for tag in tags(&text, "Relationship") {
            let Some(target) = attr(&tag, "Target") else {
                continue;
            };
            let target = resolve_target(&source, &unescape(target));
            if target.starts_with("http://")
                || target.starts_with("https://")
                || target.starts_with("mailto:")
            {
                continue;
            }
            if !parts.contains_key(&target) {
                let id = attr(&tag, "Id").unwrap_or("?");
                let owner = if source.is_empty() { "package" } else { &source };
                problems.push(format!(
                    "{owner} relationship {id} points at missing part {target}"
                ));
            }
        }
    }
    problems
}

/// A one-line reason a package is broken, for a tool result.
pub fn problems_summary(problems: &[String]) -> Option<String> {
    if problems.is_empty() {
        return None;
    }
    let shown: Vec<&str> = problems.iter().take(3).map(String::as_str).collect();
    Some(if problems.len() > shown.len() {
        format!("{} (and {} more)", shown.join("; "), problems.len() - shown.len())
    } else {
        shown.join("; ")
    })
}

/// Write a package and refuse to keep one a viewer would offer to repair.
pub fn write_checked(package: &Package, path: &Path, kind: &str) -> Result<(), String> {
    package.write(path)?;
    let problems = problems(path);
    if let Some(summary) = problems_summary(&problems) {
        let _ = std::fs::remove_file(path);
        return Err(format!("the {kind} did not hold together: {summary}"));
    }
    Ok(())
}

/// The relationship types each format uses, spelled once.
pub mod rel {
    pub const OFFICE_DOCUMENT: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument";
    pub const CORE_PROPERTIES: &str =
        "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties";
    pub const EXTENDED_PROPERTIES: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties";
    pub const STYLES: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles";
    pub const NUMBERING: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering";
    pub const SLIDE: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide";
    pub const SLIDE_LAYOUT: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout";
    pub const SLIDE_MASTER: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster";
    pub const NOTES_SLIDE: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide";
    pub const NOTES_MASTER: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster";
    pub const THEME: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme";
    pub const WORKSHEET: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet";
    pub const PRES_PROPS: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps";
    pub const VIEW_PROPS: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps";
    pub const TABLE_STYLES: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles";
    pub const SHARED_STRINGS: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings";
    pub const FOOTER: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer";
    pub const IMAGE: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image";
    pub const CHART: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart";
    pub const DRAWING: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing";
}

pub const CT_PRESENTATION: &str = "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml";
pub const CT_SLIDE: &str = "application/vnd.openxmlformats-officedocument.presentationml.slide+xml";
pub const CT_SLIDE_LAYOUT: &str = "application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml";
pub const CT_SLIDE_MASTER: &str = "application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml";
pub const CT_NOTES_SLIDE: &str = "application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml";
pub const CT_NOTES_MASTER: &str = "application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml";
pub const CT_THEME: &str = "application/vnd.openxmlformats-officedocument.theme+xml";
pub const CT_PRES_PROPS: &str = "application/vnd.openxmlformats-officedocument.presentationml.presProps+xml";
pub const CT_VIEW_PROPS: &str = "application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml";
pub const CT_TABLE_STYLES: &str = "application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml";
pub const CT_DOCUMENT: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml";
pub const CT_FOOTER: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml";
pub const CT_CHART: &str = "application/vnd.openxmlformats-officedocument.drawingml.chart+xml";
pub const CT_DRAWING: &str = "application/vnd.openxmlformats-officedocument.drawing+xml";
pub const CT_STYLES: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml";
pub const CT_NUMBERING: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml";
pub const CT_WORKBOOK: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml";
pub const CT_WORKSHEET: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml";
pub const CT_XL_STYLES: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml";
pub const CT_SHARED_STRINGS: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml";
pub const CT_CORE: &str = "application/vnd.openxmlformats-package.core-properties+xml";
pub const CT_APP: &str = "application/vnd.openxmlformats-officedocument.extended-properties+xml";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_relative_target_resolves_against_its_part() {
        assert_eq!(
            resolve_target("ppt/slides/slide1.xml", "../slideLayouts/slideLayout1.xml"),
            "ppt/slideLayouts/slideLayout1.xml"
        );
        assert_eq!(resolve_target("", "word/document.xml"), "word/document.xml");
    }

    #[test]
    fn rels_names_round_trip() {
        assert_eq!(rels_for_part("word/document.xml"), "word/_rels/document.xml.rels");
        assert_eq!(part_for_rels("word/_rels/document.xml.rels"), "word/document.xml");
        assert_eq!(rels_for_part(""), "_rels/.rels");
    }

    #[test]
    fn an_attribute_is_matched_by_its_whole_name() {
        let sheet = "<sheet name=\"Spend\" sheetId=\"3\" r:id=\"rId1\"/>";
        assert_eq!(attr(sheet, "r:id"), Some("rId1"));
        assert_eq!(attr(sheet, "sheetId"), Some("3"));
        assert_eq!(attr(sheet, "name"), Some("Spend"));
        // The failures that read the wrong attribute: a suffix, a prefix, and a
        // name that only appears inside another attribute's value.
        assert_eq!(attr(sheet, "id"), None);
        assert_eq!(attr(sheet, "Id"), None);
        // `customWidth` must not answer a question about `width`.
        assert_eq!(
            attr("<col min=\"1\" customWidth=\"1\" width=\"9\"/>", "width"),
            Some("9")
        );
        assert_eq!(attr("<mergeCell ref=\"A1:C1\"/>", "ref"), Some("A1:C1"));
        assert_eq!(attr("<v>12</v>", "v"), None);
    }

    #[test]
    fn a_prefix_is_only_used_when_the_part_declares_it() {
        assert!(undeclared_prefixes(
            "<worksheet xmlns=\"m\" xmlns:r=\"r\"><drawing r:id=\"rId1\"/></worksheet>"
        )
        .is_empty());
        // The shape that made Excel repair a workbook: an `r:id` on a root that
        // never declared `r`.
        assert_eq!(
            undeclared_prefixes("<worksheet xmlns=\"m\"><drawing r:id=\"rId1\"/></worksheet>"),
            vec!["r".to_string()]
        );
        // A declaration on an ancestor covers the elements inside it, and text
        // that merely contains a colon is not a name.
        assert!(undeclared_prefixes("<a:root xmlns:a=\"x\"><a:child><a:leaf/></a:child><a:t>Note: x</a:t></a:root>").is_empty());
        assert_eq!(
            undeclared_prefixes("<a:root xmlns:a=\"x\"><b:child/></a:root>"),
            vec!["b".to_string()]
        );
    }

    #[test]
    fn text_is_escaped_once() {
        assert_eq!(escape("a & <b>"), "a &amp; &lt;b&gt;");
    }
}
