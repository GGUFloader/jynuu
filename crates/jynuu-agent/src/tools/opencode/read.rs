//! Port of OpenCode `tool/plugin/read.ts`, `tool/read-filesystem.ts` and the
//! media sniffing in `mime.ts`.
//!
//! One call returns one page: a file's numbered lines, a directory's entries,
//! or a media summary. Limits, headers, footers and error messages follow the
//! TypeScript source.

use super::support::path::{self, contains, relative_path, resolve_path};
use super::support::text::{decode_ignore_bom, text_boundary_head};
use crate::tools::{arg_str, Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const MAX_READ_LINES: usize = 2_000;
pub const MAX_READ_BYTES: usize = 50 * 1024;
pub const MAX_MEDIA_INGEST_BYTES: u64 = 20 * 1024 * 1024;
const FIRST_CHUNK: usize = 256 * 1024;
const MAX_SCAN_CHUNK: usize = 4 * 1024 * 1024;
const TAIL_LINES: usize = 100;
pub const EXCERPT_CHARS: usize = 2_000;
const EXCERPT_BYTES: usize = 4 * (EXCERPT_CHARS + 1);

const MEDIA_MIMES: &[&str] = &[
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "application/pdf",
];

const AUDIO_VIDEO_MIMES: &[&str] = &[
    "audio/wav",
    "audio/mpeg",
    "audio/aiff",
    "audio/aac",
    "audio/ogg",
    "audio/flac",
    "audio/mp4",
    "video/mp4",
    "video/mpeg",
    "video/quicktime",
    "video/x-msvideo",
    "video/x-flv",
    "video/webm",
    "video/x-ms-wmv",
    "video/3gpp",
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PageInput {
    pub offset: Option<i64>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OversizedLine {
    pub line: i64,
    pub bytes: usize,
    pub excerpt: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextPage {
    pub content: String,
    pub offset: i64,
    pub line_count: usize,
    pub next: Option<i64>,
    pub oversized: Option<OversizedLine>,
    /// The file's line count. The pager stops at the page edge, so this is
    /// counted separately; the read ledger uses it to say "of N".
    pub total_lines: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadOutput {
    Text(TextPage),
    Directory {
        entries: Vec<String>,
        next: Option<i64>,
    },
    Media {
        mime: String,
        name: String,
        uri: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError {
    NotFound,
    Binary { resource: String },
    MediaTooLarge { resource: String, maximum_bytes: u64 },
    PathKind { resource: String, expected: &'static str },
    DirectoryOffset { resource: String },
    Failed(String),
}

impl ReadError {
    pub fn message(&self) -> String {
        match self {
            Self::NotFound => "File not found".to_string(),
            Self::Binary { resource } => format!("Cannot read binary file: {resource}"),
            Self::MediaTooLarge { resource, maximum_bytes } => {
                format!("Media exceeds {maximum_bytes} byte ingestion limit: {resource}")
            }
            Self::PathKind { resource, expected } => format!("Path is not {expected}: {resource}"),
            Self::DirectoryOffset { resource } => {
                format!("A negative offset only works for files, and {resource} is a directory")
            }
            Self::Failed(message) => message.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// read-filesystem.ts
// ---------------------------------------------------------------------------

fn read_range(path: &Path, offset: u64, length: usize) -> std::io::Result<Vec<u8>> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut buffer = vec![0u8; length];
    let mut filled = 0;
    while filled < length {
        let read = file.read(&mut buffer[filled..])?;
        if read == 0 {
            break;
        }
        filled += read;
    }
    buffer.truncate(filled);
    Ok(buffer)
}

/// Read a path as OpenCode's `ReadToolFileSystem.read` does.
pub fn read_path(absolute: &Path, resource: &str, page: PageInput) -> Result<ReadOutput, ReadError> {
    let metadata = fs::metadata(absolute).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            ReadError::NotFound
        } else {
            ReadError::Failed(format!("Unable to read {resource}"))
        }
    })?;
    if metadata.is_dir() {
        if page.offset.is_some_and(|offset| offset < 0) {
            return Err(ReadError::DirectoryOffset { resource: resource.to_string() });
        }
        let sep = if resource.starts_with("skill://") {
            "/"
        } else {
            path::platform_sep()
        };
        return list_directory(absolute, page, sep, resource);
    }
    if !metadata.is_file() {
        return Err(ReadError::PathKind { resource: resource.to_string(), expected: "a file or directory" });
    }

    let size = metadata.len();
    let first_len = (size as usize).min(FIRST_CHUNK);
    let first = read_range(absolute, 0, first_len)
        .map_err(|_| ReadError::Failed(format!("Unable to read {resource}")))?;

    if let Some(media) = detect_media(&first) {
        if MEDIA_MIMES.contains(&media) || AUDIO_VIDEO_MIMES.contains(&media) {
            if size > MAX_MEDIA_INGEST_BYTES {
                return Err(ReadError::MediaTooLarge {
                    resource: resource.to_string(),
                    maximum_bytes: MAX_MEDIA_INGEST_BYTES,
                });
            }
            let name = absolute
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            return Ok(ReadOutput::Media {
                mime: media.to_string(),
                name,
                uri: file_uri(absolute),
            });
        }
    }

    let paged = size > MAX_READ_BYTES as u64 || page.offset.is_some() || page.limit.is_some();
    if !paged {
        if first.contains(&0) {
            return Err(ReadError::Binary { resource: resource.to_string() });
        }
        let content = decode_default_bom(&first);
        let lines: Vec<&str> = content.split('\n').collect();
        let count = if lines.last() == Some(&"") { lines.len() - 1 } else { lines.len() };
        if count <= MAX_READ_LINES && content.len() <= MAX_READ_BYTES {
            return Ok(ReadOutput::Text(TextPage {
                content,
                offset: 1,
                line_count: count,
                next: None,
                oversized: None,
                total_lines: count,
            }));
        }
    }

    text_page(absolute, resource, size, first, page)
}

/// `new TextDecoder().decode(bytes)`: UTF-8 with a leading BOM removed.
fn decode_default_bom(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    text.strip_prefix('\u{FEFF}').unwrap_or(&text).to_string()
}

fn file_uri(absolute: &Path) -> String {
    let text = path::slash(&absolute.to_string_lossy());
    if text.starts_with('/') {
        format!("file://{text}")
    } else {
        format!("file:///{text}")
    }
}

fn list_directory(absolute: &Path, page: PageInput, sep: &str, resource: &str) -> Result<ReadOutput, ReadError> {
    let offset = page.offset.filter(|offset| *offset != 0).unwrap_or(1);
    let limit = page.limit.unwrap_or(MAX_READ_LINES).min(MAX_READ_LINES);
    let read = fs::read_dir(absolute)
        .map_err(|_| ReadError::PathKind { resource: resource.to_string(), expected: "a file or directory" })?;
    let mut visible: Vec<(String, bool)> = Vec::new();
    for entry in read.flatten() {
        let Ok(kind) = fs::metadata(entry.path()) else { continue };
        let is_dir = kind.is_dir();
        if !is_dir && !kind.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let rendered = if is_dir { format!("{name}{sep}") } else { name };
        visible.push((rendered, is_dir));
    }
    visible.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase()))
            .then_with(|| a.0.cmp(&b.0))
    });
    let start = (offset - 1).max(0) as usize;
    let selected: Vec<String> = visible.iter().skip(start).take(limit).map(|item| item.0.clone()).collect();
    let next = if start + selected.len() < visible.len() {
        Some(offset + selected.len() as i64)
    } else {
        None
    };
    Ok(ReadOutput::Directory { entries: selected, next })
}

#[derive(Debug, Clone, Copy)]
struct Checkpoint {
    byte: i64,
    length: usize,
    first_line: i64,
    start: i64,
    last_line: i64,
}

struct TextPager<'a> {
    path: &'a Path,
    size: u64,
    first: Vec<u8>,
    requested: i64,
    page_limit: Option<usize>,
    limit: usize,
    entries: Vec<String>,
    used: usize,
    from: i64,
    tail: bool,
    consumed: usize,
    next: Option<i64>,
    first_nul: Option<u64>,
    oversized: Option<OversizedLine>,
}

impl<'a> TextPager<'a> {
    fn reread(&self, offset: u64, length: usize) -> std::io::Result<Vec<u8>> {
        let mut result = vec![0u8; length];
        let mut filled = 0usize;
        while filled < length {
            let more = read_range(self.path, offset + filled as u64, length - filled)?;
            if more.is_empty() {
                break;
            }
            result[filled..filled + more.len()].copy_from_slice(&more);
            filled += more.len();
        }
        result.truncate(filled);
        Ok(result)
    }

    fn collect(&mut self, point: &Checkpoint, chunk: &[u8]) -> std::io::Result<()> {
        let mut start = point.start;
        let mut local = (start - point.byte).max(0) as usize;
        let mut line = point.first_line;
        while line < self.from && local < chunk.len() {
            if chunk[local] == b'\n' {
                line += 1;
                start = point.byte + local as i64 + 1;
            }
            local += 1;
        }

        line = line.max(self.from);
        while line <= point.last_line {
            if !self.tail && (self.entries.len() >= self.limit || self.used >= MAX_READ_BYTES) {
                self.next = Some(line);
                return Ok(());
            }
            let lf = chunk
                .get(local.min(chunk.len())..)
                .and_then(|rest| rest.iter().position(|byte| *byte == b'\n'))
                .map(|position| local.min(chunk.len()) + position);
            let end: i64 = point.byte + lf.map(|index| index as i64).unwrap_or(chunk.len() as i64);
            let bytes = (end - start).max(0) as usize;
            let too_large = bytes > MAX_READ_BYTES;
            if too_large && !self.tail && !self.entries.is_empty() {
                self.next = Some(line);
                return Ok(());
            }
            let length = if too_large { EXCERPT_BYTES } else { bytes };
            let data: Vec<u8> = if start >= point.byte {
                let begin = (start - point.byte) as usize;
                let begin = begin.min(chunk.len());
                let finish = (begin + length).min(chunk.len());
                chunk[begin..finish].to_vec()
            } else if start >= 0 && start as usize + length <= self.first.len() {
                self.first[start as usize..start as usize + length].to_vec()
            } else if start >= 0 {
                self.reread(start as u64, length)?
            } else {
                Vec::new()
            };
            let mut text = decode_ignore_bom(&data);
            if text.starts_with('\u{FEFF}')
                && (start == 0
                    || (!self.tail && line == self.from && (self.first.len() as u64) < self.size))
            {
                text.remove(0);
            }
            if too_large {
                let excerpt = text_boundary_head(&text, EXCERPT_CHARS);
                self.oversized = Some(OversizedLine { line, bytes, excerpt });
                self.consumed = (end + i64::from(lf.is_some())) as usize;
                if !self.tail {
                    if (self.consumed as u64) < self.size {
                        self.next = Some(line + 1);
                    }
                    return Ok(());
                }
                // A tail keeps only the lines after it.
                self.entries.clear();
                self.used = 0;
                self.from = line + 1;
            } else {
                if text.ends_with('\r') {
                    text.pop();
                }
                let cost = text.len() + usize::from(!self.entries.is_empty());
                if !self.tail && !self.entries.is_empty() && self.used + cost > MAX_READ_BYTES {
                    self.next = Some(line);
                    return Ok(());
                }
                self.entries.push(text);
                self.used += cost;
                self.consumed = (end + i64::from(lf.is_some())) as usize;
            }
            local = lf.map(|index| index + 1).unwrap_or(0);
            start = end + 1;
            line += 1;
        }
        Ok(())
    }
}

fn text_page(
    absolute: &Path,
    resource: &str,
    size: u64,
    first: Vec<u8>,
    page: PageInput,
) -> Result<ReadOutput, ReadError> {
    let requested = page.offset.filter(|offset| *offset != 0).unwrap_or(1);
    let limit = page.limit.unwrap_or(MAX_READ_LINES).min(MAX_READ_LINES);
    let mut pager = TextPager {
        path: absolute,
        size,
        first,
        requested,
        page_limit: page.limit,
        limit,
        entries: Vec::new(),
        used: 0,
        from: requested,
        tail: false,
        consumed: 0,
        next: None,
        first_nul: None,
        oversized: None,
    };
    let mut checkpoints: Vec<Checkpoint> = Vec::new();
    let mut byte: u64 = 0;
    let mut total: i64 = 0;
    let mut start: i64 = 0;
    let mut chunk: Vec<u8> = pager.first.clone();
    let mut last_byte: u64 = 0;

    while !chunk.is_empty() {
        last_byte = byte;
        if pager.first_nul.is_none() {
            if let Some(position) = chunk.iter().position(|byte| *byte == 0) {
                pager.first_nul = Some(byte + position as u64);
            }
        }
        let count = chunk.iter().filter(|byte| **byte == b'\n').count() as i64;
        if count > 0 {
            let point = Checkpoint {
                byte: byte as i64,
                length: chunk.len(),
                first_line: total + 1,
                start,
                last_line: total + count,
            };
            checkpoints.push(point);
            total += count;
            if requested > 0 && total >= requested {
                pager.collect(&point, &chunk).map_err(|_| ReadError::Failed(format!("Unable to read {resource}")))?;
            }
            start = byte as i64 + chunk.iter().rposition(|byte| *byte == b'\n').map(|i| i as i64).unwrap_or(-1) + 1;
        }
        byte += chunk.len() as u64;
        if pager.next.is_none()
            && (pager.entries.len() >= limit
                || pager.used >= MAX_READ_BYTES
                || (!pager.entries.is_empty() && byte as i64 - start > MAX_READ_BYTES as i64))
            && (pager.consumed as u64) < byte
        {
            pager.next = Some(requested + pager.entries.len() as i64);
        }
        if pager.next.is_some() || byte >= size {
            break;
        }
        let length = if !pager.entries.is_empty()
            || (requested > 0 && total >= requested - 1 && byte as i64 - start <= MAX_READ_BYTES as i64)
        {
            FIRST_CHUNK as u64
        } else {
            (FIRST_CHUNK as u64).max((chunk.len() as u64 * 4).min(MAX_SCAN_CHUNK as u64))
        };
        let want = length.min(size.saturating_sub(byte));
        if want == 0 {
            break;
        }
        let more = read_range(absolute, byte, want as usize)
            .map_err(|_| ReadError::Failed(format!("Unable to read {resource}")))?;
        if more.is_empty() {
            break;
        }
        chunk = more;
    }

    // EOF ends an unterminated line. A trailing newline already ended the last one.
    if pager.next.is_none() && start < byte as i64 {
        total += 1;
        let point = Checkpoint {
            byte: last_byte as i64,
            length: chunk.len(),
            first_line: total,
            start,
            last_line: total,
        };
        checkpoints.push(point);
        if requested > 0 && total >= requested {
            pager.collect(&point, &chunk).map_err(|_| ReadError::Failed(format!("Unable to read {resource}")))?;
        }
    }

    if requested < 0 || requested > total {
        pager.tail = requested > total;
        let tail_window = (page.limit.filter(|limit| *limit != 0).unwrap_or(TAIL_LINES)).min(TAIL_LINES) as i64;
        pager.from = 1i64.max(
            total + 1
                + if pager.tail {
                    -tail_window
                } else {
                    requested
                },
        );
        for point in &checkpoints {
            if point.last_line < pager.from {
                continue;
            }
            let bytes = if point.byte == 0 {
                pager.first.clone()
            } else if point.byte as u64 == last_byte {
                chunk.clone()
            } else {
                pager
                    .reread(point.byte as u64, point.length)
                    .map_err(|_| ReadError::Failed(format!("Unable to read {resource}")))?
            };
            pager
                .collect(point, &bytes)
                .map_err(|_| ReadError::Failed(format!("Unable to read {resource}")))?;
            if pager.next.is_some() {
                break;
            }
        }
        if pager.tail {
            while pager.used > MAX_READ_BYTES && pager.entries.len() > 1 {
                let first = pager.entries.remove(0);
                pager.used -= first.len() + 1;
                pager.from += 1;
            }
            pager.consumed = byte as usize;
        }
    }

    if pager.first_nul.is_some_and(|nul| nul < pager.consumed as u64) {
        return Err(ReadError::Binary { resource: resource.to_string() });
    }

    let shown = if pager.entries.is_empty() { pager.oversized.clone() } else { None };
    let offset = shown.as_ref().map(|line| line.line).unwrap_or(pager.from);
    let total_lines = if pager.next.is_some() {
        count_total_lines(absolute, size).unwrap_or(total.max(0) as usize)
    } else {
        total.max(0) as usize
    };
    Ok(ReadOutput::Text(TextPage {
        content: pager.entries.join("\n"),
        offset,
        line_count: pager.entries.len(),
        next: pager.next,
        oversized: shown,
        total_lines,
    }))
}

/// The file's line count, scanned in chunks. A trailing newline ends the last
/// line; an unterminated tail counts as one more.
fn count_total_lines(absolute: &Path, size: u64) -> Option<usize> {
    if size == 0 {
        return Some(0);
    }
    let mut file = File::open(absolute).ok()?;
    let mut buffer = vec![0u8; 64 * 1024];
    let mut newlines: u64 = 0;
    let mut last = 0u8;
    loop {
        let read = file.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        newlines += buffer[..read].iter().filter(|byte| **byte == b'\n').count() as u64;
        last = buffer[read - 1];
    }
    Some((newlines + u64::from(last != b'\n')) as usize)
}

// ---------------------------------------------------------------------------
// mime.ts media sniffing
// ---------------------------------------------------------------------------

fn starts_with(bytes: &[u8], prefix: &[u8]) -> bool {
    bytes.starts_with(prefix)
}

pub fn detect_media(bytes: &[u8]) -> Option<&'static str> {
    if starts_with(bytes, &[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]) {
        return Some("image/png");
    }
    if starts_with(bytes, &[0xff, 0xd8, 0xff]) {
        return Some("image/jpeg");
    }
    if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 18 && starts_with(bytes, b"BM") {
        let pixels = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]);
        let dib = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
        if matches!(dib, 12 | 16 | 40 | 52 | 56 | 64 | 108 | 124) && pixels >= 14 + dib {
            return Some("image/bmp");
        }
    }
    if starts_with(bytes, b"%PDF-") {
        return Some("application/pdf");
    }
    if starts_with(bytes, b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        return Some("image/webp");
    }
    if let Some(container) = detect_container(bytes) {
        return Some(container);
    }
    if let Some(position) = late_pdf(bytes) {
        if position > 0 && is_text(&bytes[..position]) && !is_text(bytes) {
            return Some("application/pdf");
        }
    }
    None
}

fn detect_container(bytes: &[u8]) -> Option<&'static str> {
    if starts_with(bytes, b"RIFF") {
        match bytes.get(8..12) {
            Some(b"WAVE") => return Some("audio/wav"),
            Some(b"AVI ") => return Some("video/x-msvideo"),
            _ => {}
        }
    }
    if starts_with(bytes, b"ID3") || starts_with(bytes, &[0xff, 0xfb]) || starts_with(bytes, &[0xff, 0xf3]) {
        return Some("audio/mpeg");
    }
    if starts_with(bytes, b"OggS") {
        return Some("audio/ogg");
    }
    if starts_with(bytes, b"fLaC") {
        return Some("audio/flac");
    }
    if starts_with(bytes, &[0x1a, 0x45, 0xdf, 0xa3]) {
        return Some("video/webm");
    }
    if starts_with(bytes, b"FLV") {
        return Some("video/x-flv");
    }
    if starts_with(bytes, &[0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11]) {
        return Some("video/x-ms-wmv");
    }
    if starts_with(bytes, b"FORM") && matches!(bytes.get(8..12), Some(b"AIFF") | Some(b"AIFC")) {
        return Some("audio/aiff");
    }
    if starts_with(bytes, &[0x00, 0x00, 0x01, 0xba]) || starts_with(bytes, &[0x00, 0x00, 0x01, 0xb3]) {
        return Some("video/mpeg");
    }
    if bytes.len() >= 2 && bytes[0] == 0xff && (bytes[1] == 0xf1 || bytes[1] == 0xf9) {
        return Some("audio/aac");
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        let brand = &bytes[8..12];
        if brand == b"M4A " {
            return Some("audio/mp4");
        }
        if brand == b"qt  " {
            return Some("video/quicktime");
        }
        if brand.starts_with(b"3gp") {
            return Some("video/3gpp");
        }
        if brand == b"avif" {
            return Some("image/avif");
        }
        if brand == b"heic" || brand == b"heix" || brand == b"mif1" {
            return Some("image/heic");
        }
        return Some("video/mp4");
    }
    None
}

fn late_pdf(bytes: &[u8]) -> Option<usize> {
    let window = &bytes[..bytes.len().min(1024)];
    for position in 0..window.len() {
        if window[position..].starts_with(b"%PDF-") {
            let rest = &window[position + 5..];
            if rest.len() >= 7
                && rest[0].is_ascii_digit()
                && rest[1] == b'.'
                && rest[2].is_ascii_digit()
                && rest[3].is_ascii_whitespace()
                && rest[4] == b'%'
                && rest[5..9].iter().all(|byte| *byte >= 0x80)
            {
                return Some(position);
            }
        }
    }
    None
}

fn is_text(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if bytes.contains(&0) {
        return false;
    }
    if std::str::from_utf8(bytes).is_err() {
        return false;
    }
    let controls = bytes
        .iter()
        .filter(|byte| **byte < 9 || (**byte > 13 && **byte < 32))
        .count();
    controls as f64 / bytes.len() as f64 <= 0.3
}

// ---------------------------------------------------------------------------
// read.ts: model content and missing-path recovery
// ---------------------------------------------------------------------------

fn media_kind(mime: &str) -> &'static str {
    if mime == "application/pdf" {
        "PDF"
    } else if mime.starts_with("audio/") {
        "Audio"
    } else if mime.starts_with("video/") {
        "Video"
    } else {
        "Image"
    }
}

fn human_size(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / 1024.0 / 1024.0)
    } else {
        format!("{} KB", (bytes as f64 / 1024.0).ceil() as u64)
    }
}

/// `toModelContent(path, offset, output)`.
pub fn to_model_content(path: &str, offset: Option<i64>, output: &ReadOutput) -> String {
    match output {
        ReadOutput::Media { mime, .. } => {
            format!("{} read successfully: {path} [{mime}]", media_kind(mime))
        }
        ReadOutput::Directory { entries, next } => {
            let start = offset.filter(|offset| *offset != 0).unwrap_or(1);
            let mut content = Vec::new();
            if entries.is_empty() {
                content.push(format!("Read directory {path}, 0 entries"));
            } else {
                content.push(format!(
                    "Read directory {path}, entries {start}-{}",
                    start + entries.len() as i64 - 1
                ));
            }
            content.extend(entries.iter().cloned());
            if let Some(next) = next {
                content.push(format!("[Output truncated. Continue reading with offset: {next}]"));
            }
            content.join("\n")
        }
        ReadOutput::Text(page) => {
            let start = page.offset;
            let past_end = offset.is_some_and(|offset| start < offset);
            if let Some(oversized) = &page.oversized {
                let mut content = vec![format!(
                    "Read file {path}, line {}{}",
                    oversized.line,
                    if past_end {
                        format!(
                            " (offset {} is past the end; the file has {} {})",
                            offset.unwrap_or_default(),
                            oversized.line,
                            if oversized.line == 1 { "line" } else { "lines" }
                        )
                    } else {
                        String::new()
                    }
                )];
                content.push(format!(
                    "{}: [line {} is {}; only its first 2,000 characters are shown below]",
                    oversized.line,
                    oversized.line,
                    human_size(oversized.bytes)
                ));
                content.push(oversized.excerpt.clone());
                if let Some(next) = page.next {
                    content.push(format!("[Output truncated. Continue reading with offset: {next}]"));
                }
                return content.join("\n");
            }
            let lines: Vec<&str> = if page.line_count == 0 {
                Vec::new()
            } else {
                page.content.split('\n').take(page.line_count).collect()
            };
            let total = start + lines.len() as i64 - 1;
            let mut content = vec![format!(
                "{}{}",
                if lines.is_empty() {
                    format!("Read file {path}, 0 lines")
                } else {
                    format!("Read file {path}, lines {start}-{total}")
                },
                if past_end {
                    format!(
                        " (offset {} is past the end; the file has {} {})",
                        offset.unwrap_or_default(),
                        total,
                        if total == 1 { "line" } else { "lines" }
                    )
                } else {
                    String::new()
                }
            )];
            for (index, line) in lines.iter().enumerate() {
                content.push(format!("{}: {line}", start + index as i64));
            }
            if let Some(next) = page.next {
                content.push(format!("[Output truncated. Continue reading with offset: {next}]"));
            }
            content.join("\n")
        }
    }
}

/// `canonical` from read.ts: NFC-ish normalization of look-alike characters.
fn canonical(name: &str) -> String {
    name.chars()
        .map(|c| match c {
            '\u{00a0}' | '\u{202f}' => ' ',
            '\u{2018}' | '\u{2019}' => '\'',
            other => other,
        })
        .collect()
}

fn stem(name: &str) -> &str {
    let bytes = name.as_bytes();
    let mut last_dot = None;
    for (index, byte) in bytes.iter().enumerate() {
        if *byte == b'.' {
            last_dot = Some(index);
        }
    }
    // Node's path.extname: extension of a basename, not a leading dot.
    let base_start = name.rfind(['/', '\\']).map(|index| index + 1).unwrap_or(0);
    match last_dot {
        Some(index) if index > base_start && index + 1 <= name.len() => &name[..index],
        _ => name,
    }
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut current = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            current[j] = (previous[j] + 1)
                .min(current[j - 1] + 1)
                .min(previous[j - 1] + usize::from(a[i - 1] != b[j - 1]));
        }
        previous = current;
    }
    previous[b.len()]
}

/// `similar(names, requested)`: ranked suggestions for a missing path.
pub fn similar(names: &[String], requested: &str) -> Vec<String> {
    let name = requested.to_lowercase();
    let wanted = stem(&name).to_string();
    let typos = if wanted.chars().count() < 3 {
        0
    } else if wanted.chars().count() < 5 {
        1
    } else {
        2
    };
    let tier = |candidate: &str| -> Option<u8> {
        if candidate == name {
            return Some(1);
        }
        if canonical(candidate) == canonical(&name) {
            return None;
        }
        let found = stem(candidate).to_string();
        if found == wanted {
            return Some(2);
        }
        let min_len = found.chars().count().min(wanted.chars().count());
        if min_len >= 3
            && (candidate.contains(&name)
                || name.contains(candidate)
                || found.contains(&wanted)
                || wanted.contains(&found))
        {
            return Some(3);
        }
        if typos > 0
            && found.chars().count().abs_diff(wanted.chars().count()) <= typos
            && edit_distance(&found, &wanted) <= typos
        {
            return Some(4);
        }
        None
    };
    let mut matches: Vec<(String, u8, usize)> = names
        .iter()
        .filter(|entry| entry.as_str() != requested)
        .filter_map(|entry| {
            let lower = entry.to_lowercase();
            let rank = tier(&lower)?;
            Some((entry.clone(), rank, edit_distance(&lower, &name)))
        })
        .collect();
    matches.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase()))
            .then_with(|| a.0.cmp(&b.0))
    });
    matches.into_iter().take(3).map(|item| item.0).collect()
}

fn did_you_mean(suggestions: &[String]) -> Vec<String> {
    if suggestions.is_empty() {
        Vec::new()
    } else {
        vec![format!(
            "Did you mean one of these?\n{}",
            suggestions.iter().take(3).cloned().collect::<Vec<_>>().join("\n")
        )]
    }
}

fn dirname_text(input: &str) -> String {
    let normalized = input.replace('\\', "/");
    match normalized.rfind('/') {
        Some(0) => "/".to_string(),
        Some(index) => input[..index].to_string(),
        None => ".".to_string(),
    }
}

fn basename_text(input: &str) -> String {
    input
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(input)
        .to_string()
}

fn join_display(dir: &str, name: &str) -> String {
    if dir.is_empty() || dir == "." {
        name.to_string()
    } else if dir.ends_with('/') || dir.ends_with('\\') {
        format!("{dir}{name}")
    } else {
        format!("{dir}{}{name}", path::platform_sep())
    }
}

fn list_names(dir: &Path) -> Option<Vec<String>> {
    let read = fs::read_dir(dir).ok()?;
    let mut names: Vec<String> = read
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    Some(names)
}

struct Missing<'a> {
    input: &'a str,
    absolute: &'a Path,
    workspace: &'a Path,
}

fn alternate_path(absolute: &Path) -> Option<PathBuf> {
    let dir = absolute.parent()?;
    let base = canonical(absolute.file_name()?.to_string_lossy().as_ref());
    let read = fs::read_dir(dir).ok()?;
    let mut matches = Vec::new();
    for entry in read.flatten() {
        let Ok(metadata) = fs::metadata(entry.path()) else { continue };
        if !metadata.is_file() {
            continue;
        }
        if canonical(entry.file_name().to_string_lossy().as_ref()) == base {
            matches.push(entry.path());
        }
    }
    if matches.len() == 1 {
        Some(matches.remove(0))
    } else {
        None
    }
}

fn reroot(missing: &Missing<'_>) -> Vec<String> {
    let root = missing.workspace;
    if contains(root, missing.absolute) {
        return Vec::new();
    }
    let Some(parent) = root.parent() else { return Vec::new() };
    if !contains(parent, missing.absolute) {
        return Vec::new();
    }
    let relative = relative_path(parent, missing.absolute);
    let candidate = path::lexical_normalize(&root.join(relative));
    if !candidate.exists() {
        return Vec::new();
    }
    if missing.input.starts_with('/') || missing.input.starts_with("~/") || missing.absolute.is_absolute() {
        vec![candidate.to_string_lossy().into_owned()]
    } else {
        vec![path::resource(root, &candidate)]
    }
}

fn missing_folder(missing: &Missing<'_>, folder: &Path, moved: Vec<String>) -> String {
    let mut child = folder.to_path_buf();
    let mut parent = folder.parent().map(Path::to_path_buf).unwrap_or_else(|| folder.to_path_buf());
    while parent != child {
        match list_names(&parent) {
            None => {
                let next = parent.parent().map(Path::to_path_buf).unwrap_or_else(|| parent.clone());
                if next == parent {
                    break;
                }
                child = parent;
                parent = next;
            }
            Some(names) => {
                let child_name = child.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
                let mut suggestions = moved.clone();
                for entry in similar(&names, &child_name) {
                    suggestions.push(parent.join(entry).to_string_lossy().into_owned());
                }
                let mut parts = vec![
                    format!("File not found: {}", missing.input),
                    format!(
                        "The folder {} does not exist. The nearest folder that does is {}.",
                        child.display(),
                        parent.display()
                    ),
                ];
                parts.extend(did_you_mean(&suggestions));
                return parts.join("\n\n");
            }
        }
    }
    let mut parts = vec![format!("File not found: {}", missing.input)];
    parts.extend(did_you_mean(&moved));
    parts.join("\n\n")
}

fn missing_message(missing: &Missing<'_>) -> String {
    let moved = reroot(missing);
    let folder = missing.absolute.parent().map(Path::to_path_buf).unwrap_or_default();
    let folder_display = folder.to_string_lossy().into_owned();
    match list_names(&folder) {
        None => missing_folder(missing, &folder, moved),
        Some(names) => {
            let mut suggestions = moved;
            for entry in similar(&names, &basename_text(missing.input)) {
                suggestions.push(join_display(&dirname_text(missing.input), &entry));
            }
            let mut parts = vec![format!("File not found: {}", missing.input)];
            parts.extend(did_you_mean(&suggestions));
            let _ = folder_display;
            parts.join("\n\n")
        }
    }
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
}

/// Read `input` relative to `workspace`, with OpenCode's filename recovery and
/// missing-path diagnostics. Returns the output and the path text to show.
pub fn read_with_recovery(
    workspace: &Path,
    input: &str,
    page: PageInput,
) -> Result<(ReadOutput, String), String> {
    let absolute = resolve_path(workspace, input, home_dir().as_deref());
    let resource = path::resource(workspace, &absolute);
    match read_path(&absolute, &resource, page) {
        Ok(output) => Ok((output, input.to_string())),
        Err(ReadError::NotFound) => {
            if let Some(alternate) = alternate_path(&absolute) {
                let alternate_resource = path::resource(workspace, &alternate);
                match read_path(&alternate, &alternate_resource, page) {
                    Ok(output) => {
                        let shown = join_display(&dirname_text(input), &basename_text(&alternate.to_string_lossy()));
                        return Ok((output, shown));
                    }
                    Err(ReadError::NotFound) | Err(ReadError::PathKind { .. }) => {}
                    Err(error) => return Err(error.message()),
                }
            }
            Err(missing_message(&Missing { input, absolute: &absolute, workspace }))
        }
        Err(error) => Err(error.message()),
    }
}

// ---------------------------------------------------------------------------
// Tool
// ---------------------------------------------------------------------------

pub struct ReadTool;

pub const DESCRIPTION: &str = "Read the contents of a file or directory. Supports text files, images, and PDFs. Each text line is prefixed by its 1-based line number as <line>: <content>. The prefix is for reference and is not part of the file content. Directory entries are returned one per line. Use offset and limit to read large files or directories in sections. Prefer one larger read over many small slices, and use grep to find specific content in large files.";

#[async_trait]
impl Tool for ReadTool {
    fn name(&self) -> &'static str {
        "read"
    }

    fn description(&self) -> &'static str {
        DESCRIPTION
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File or directory to read"},
                "offset": {"type": "integer", "description": "The line or directory entry to start reading from (1-based)"},
                "limit": {"type": "integer", "minimum": 0, "description": "The maximum number of lines or directory entries to read (defaults to and capped at 2000)"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let input = arg_str(&args, "path").ok_or_else(|| {
            ToolError::Message("read requires a non-empty `path` argument".to_string())
        })?;
        let offset = args.get("offset").and_then(Value::as_i64);
        let limit = match args.get("limit") {
            None | Some(Value::Null) => None,
            Some(value) => match value.as_i64() {
                Some(limit) if limit > 0 => Some(limit as usize),
                _ => return Err(ToolError::Message("Limit must be a positive integer".to_string())),
            },
        };
        let page = PageInput { offset, limit };
        let (output, shown) = read_with_recovery(&ctx.workspace, &input, page)
            .map_err(ToolError::Message)?;
        let content = to_model_content(&shown, offset, &output);
        let summary = content.lines().next().unwrap_or("").to_string();
        let mut result = ToolOutput::text(summary, content);
        if let ReadOutput::Text(page) = &output {
            if page.line_count > 0 {
                let first = page.offset.max(1) as u64;
                let last = first + page.line_count as u64 - 1;
                let total = last.max(page.total_lines as u64);
                result = result.with_read_range(first, last, total);
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn workspace(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("opencode-read-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn read_text(workspace: &Path, input: &str, page: PageInput) -> String {
        let (output, shown) = read_with_recovery(workspace, input, page).unwrap();
        to_model_content(&shown, page.offset, &output)
    }

    #[test]
    fn a_small_file_is_numbered_from_line_one() {
        let ws = workspace("small");
        fs::write(ws.join("a.txt"), "one\ntwo\nthree\n").unwrap();
        let text = read_text(&ws, "a.txt", PageInput::default());
        assert_eq!(text, "Read file a.txt, lines 1-3\n1: one\n2: two\n3: three");
    }

    #[test]
    fn an_empty_file_says_zero_lines() {
        let ws = workspace("empty");
        fs::write(ws.join("e.txt"), "").unwrap();
        assert_eq!(read_text(&ws, "e.txt", PageInput::default()), "Read file e.txt, 0 lines");
    }

    #[test]
    fn a_page_reports_the_next_line() {
        let ws = workspace("page");
        fs::write(ws.join("a.txt"), "a\nb\nc\nd\n").unwrap();
        let page = PageInput { offset: Some(2), limit: Some(2) };
        assert_eq!(
            read_text(&ws, "a.txt", page),
            "Read file a.txt, lines 2-3\n2: b\n3: c\n[Output truncated. Continue reading with offset: 4]"
        );
    }

    #[test]
    fn an_offset_past_the_end_returns_the_tail() {
        let ws = workspace("past");
        fs::write(ws.join("a.txt"), "a\nb\nc\n").unwrap();
        let page = PageInput { offset: Some(10), limit: None };
        assert_eq!(
            read_text(&ws, "a.txt", page),
            "Read file a.txt, lines 1-3 (offset 10 is past the end; the file has 3 lines)\n1: a\n2: b\n3: c"
        );
    }

    #[test]
    fn a_negative_offset_reads_the_last_lines() {
        let ws = workspace("negative");
        fs::write(ws.join("a.txt"), "1\n2\n3\n4\n5\n").unwrap();
        let page = PageInput { offset: Some(-2), limit: None };
        assert_eq!(read_text(&ws, "a.txt", page), "Read file a.txt, lines 4-5\n4: 4\n5: 5");
    }

    #[test]
    fn a_directory_lists_folders_first_with_a_trailing_separator() {
        let ws = workspace("dir");
        fs::create_dir_all(ws.join("sub")).unwrap();
        fs::write(ws.join("b.txt"), "b").unwrap();
        fs::write(ws.join("a.txt"), "a").unwrap();
        let page = PageInput { offset: None, limit: None };
        let (output, _) = read_with_recovery(&ws, ".", page).unwrap();
        let sep = path::platform_sep();
        assert_eq!(
            output,
            ReadOutput::Directory {
                entries: vec![format!("sub{sep}"), "a.txt".to_string(), "b.txt".to_string()],
                next: None
            }
        );
        let text = to_model_content(".", None, &output);
        assert!(text.starts_with("Read directory ., entries 1-3"));
    }

    #[test]
    fn a_negative_offset_on_a_directory_is_refused() {
        let ws = workspace("dirneg");
        fs::create_dir_all(ws.join("sub")).unwrap();
        let page = PageInput { offset: Some(-1), limit: None };
        let error = read_with_recovery(&ws, ".", page).unwrap_err();
        assert_eq!(error, "A negative offset only works for files, and . is a directory");
    }

    #[test]
    fn a_binary_file_is_refused() {
        let ws = workspace("binary");
        fs::write(ws.join("bin.dat"), [0u8, 1, 2, 3]).unwrap();
        let error = read_with_recovery(&ws, "bin.dat", PageInput::default()).unwrap_err();
        assert_eq!(error, "Cannot read binary file: bin.dat");
    }

    #[test]
    fn a_png_is_reported_as_media() {
        let ws = workspace("png");
        let mut bytes = vec![0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
        bytes.extend_from_slice(&[0u8; 32]);
        fs::write(ws.join("p.png"), bytes).unwrap();
        let text = read_text(&ws, "p.png", PageInput::default());
        assert_eq!(text, "Image read successfully: p.png [image/png]");
    }

    #[test]
    fn a_missing_file_suggests_a_close_name() {
        let ws = workspace("missing");
        fs::write(ws.join("config.json"), "{}").unwrap();
        let error = read_with_recovery(&ws, "config.jsn", PageInput::default()).unwrap_err();
        assert!(error.starts_with("File not found: config.jsn\n\nDid you mean one of these?\n"));
        assert!(error.contains("config.json"));
    }

    #[test]
    fn a_look_alike_name_is_recovered() {
        let ws = workspace("case");
        fs::write(ws.join("a b.txt"), "hi\n").unwrap();
        let (output, shown) = read_with_recovery(&ws, "a\u{00a0}b.txt", PageInput::default()).unwrap();
        assert_eq!(shown, "a b.txt");
        assert_eq!(to_model_content(&shown, None, &output), "Read file a b.txt, lines 1-1\n1: hi");
    }

    #[test]
    fn a_missing_folder_names_the_nearest_existing_parent() {
        let ws = workspace("folder");
        let error = read_with_recovery(&ws, "gone/deep/file.txt", PageInput::default()).unwrap_err();
        assert!(error.contains("File not found: gone/deep/file.txt"));
        assert!(error.contains("does not exist"));
    }

    #[test]
    fn an_oversized_line_is_shown_as_an_excerpt() {
        let ws = workspace("oversized");
        let long = "x".repeat(MAX_READ_BYTES + 100);
        fs::write(ws.join("long.txt"), format!("{long}\n")).unwrap();
        let text = read_text(&ws, "long.txt", PageInput::default());
        assert!(text.starts_with("Read file long.txt, line 1\n1: [line 1 is 51 KB; only its first 2,000 characters are shown below]\n"));
        assert!(text.contains(&"x".repeat(2000)));
        assert!(!text.contains(&"x".repeat(2001)));
    }

    #[test]
    fn zero_limit_is_refused() {
        let ctx = ToolContext {
            workspace: workspace("limit"),
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: Default::default(),
            background: crate::background::BackgroundCommands::new(),
            session_id: None,
            cancel: tokio_util::sync::CancellationToken::new(),
            transport: None,
        };
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let error = runtime
            .block_on(ReadTool.execute(&ctx, json!({"path": "a.txt", "limit": 0})))
            .unwrap_err();
        assert_eq!(error.to_string(), "Limit must be a positive integer");
    }

    #[test]
    fn detect_media_matches_pdf_and_png() {
        assert_eq!(detect_media(b"%PDF-1.7\n"), Some("application/pdf"));
        assert_eq!(detect_media(b"\x89PNG\r\n\x1a\nrest"), Some("image/png"));
        assert_eq!(detect_media(b"plain text"), None);
    }

    #[test]
    fn similar_ranks_same_stem_and_case_only_differences() {
        let names = vec!["config.json".to_string(), "config.ts".to_string(), "other.rs".to_string()];
        assert_eq!(
            similar(&names, "config.jsn"),
            vec!["config.json".to_string(), "config.ts".to_string()]
        );
    }

    #[test]
    fn text_helpers_keep_crlf_out_of_lines() {
        assert_eq!(decode_default_bom(b"\xef\xbb\xbfhi"), "hi");
        assert!(!crate::tools::opencode::support::text::has_bare_lf("a\r\nb"));
    }
}
