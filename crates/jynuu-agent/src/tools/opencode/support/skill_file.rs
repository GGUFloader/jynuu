//! Port of OpenCode `config/markdown.ts` (gray-matter frontmatter parsing
//! with the sanitize fallback) and `config/plugin/skill-file.ts`
//! (`SkillFile.parse`).
//!
//! This crate has no YAML dependency, so a small YAML subset parser covers
//! frontmatter: mappings, nested mappings, block sequences, flow collections,
//! quoted and block scalars, comments and the usual scalar types. Inputs that
//! js-yaml rejects (unquoted `: ` in a plain scalar, unclosed flow
//! collections, duplicate keys, ...) fail here too, so `parseOption` skips the
//! same files the reference skips.

use super::path::{basename, dirname, lexical_normalize};
use super::skill::SkillInfo;
use serde_json::{Map, Number, Value};
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub struct Markdown {
    pub data: Value,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SkillFileParseResult {
    Parsed(SkillInfo),
    SkippedMarkdown,
    SkippedFrontmatter(String),
}

impl SkillFileParseResult {
    /// The `reason` field of a skipped result.
    pub fn skipped_reason(&self) -> Option<&'static str> {
        match self {
            Self::Parsed(_) => None,
            Self::SkippedMarkdown => Some("markdown"),
            Self::SkippedFrontmatter(_) => Some("frontmatter"),
        }
    }

    pub fn skill(self) -> Option<SkillInfo> {
        match self {
            Self::Parsed(skill) => Some(skill),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct YamlError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlowError {
    Incomplete,
    Invalid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlowStatus {
    Open,
    Closed,
    Trailing,
    Invalid,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FlowState {
    stack: Vec<char>,
    quote: Option<char>,
}

// ---- ConfigMarkdown -------------------------------------------------------

/// `ConfigMarkdown.parseOption`: gray-matter parse, or `None` when the
/// frontmatter can't be parsed even after the sanitize fallback.
pub fn parse_option(content: &str) -> Option<Markdown> {
    parse_markdown(content)
}

pub fn parse_markdown(content: &str) -> Option<Markdown> {
    if let Some(markdown) = parse_once(content) {
        return Some(markdown);
    }
    let sanitized = sanitize(content);
    if sanitized == content {
        return None;
    }
    parse_once(&sanitized)
}

fn parse_once(content: &str) -> Option<Markdown> {
    let text = content.strip_prefix('\u{feff}').unwrap_or(content);
    let Some((frontmatter, body)) = split_frontmatter(text) else {
        return Some(Markdown {
            data: Value::Object(Map::new()),
            content: text.to_string(),
        });
    };
    let data = if frontmatter.trim().is_empty() {
        Value::Object(Map::new())
    } else {
        parse_yaml_document(frontmatter).ok()?
    };
    Some(Markdown { data, content: body.to_string() })
}

/// Split `---\n<frontmatter>\n---\n<body>` like gray-matter: the opening
/// delimiter is the first line, the closing delimiter the next line equal to
/// `---`. Returns `None` when the content has no frontmatter block.
fn split_frontmatter(content: &str) -> Option<(&str, &str)> {
    let first_end = content.find('\n')?;
    if content[..first_end].trim_end_matches('\r') != "---" {
        return None;
    }
    let mut line_start = first_end + 1;
    loop {
        if line_start > content.len() {
            break;
        }
        let line_end = content[line_start..].find('\n').map(|index| line_start + index);
        let line = match line_end {
            Some(end) => &content[line_start..end],
            None => &content[line_start..],
        };
        if line.trim_end_matches('\r') == "---" {
            let mut frontmatter = &content[first_end + 1..line_start];
            frontmatter = frontmatter.strip_suffix('\n').unwrap_or(frontmatter);
            frontmatter = frontmatter.strip_suffix('\r').unwrap_or(frontmatter);
            let body_start = match line_end {
                Some(end) => end + 1,
                None => content.len(),
            };
            return Some((frontmatter, trim_body(&content[body_start..])));
        }
        match line_end {
            Some(end) => line_start = end + 1,
            None => break,
        }
    }
    None
}

/// gray-matter's `content.replace(/^\s*\n/, '')`.
fn trim_body(body: &str) -> &str {
    let leading_len: usize =
        body.chars().take_while(|ch| ch.is_whitespace()).map(char::len_utf8).sum();
    let leading = &body[..leading_len];
    match leading.rfind('\n') {
        Some(index) => &body[index + 1..],
        None => body,
    }
}

/// `ConfigMarkdown.sanitize`: retry unquoted colons and leading tags in
/// frontmatter values as YAML block scalars.
pub fn sanitize(content: &str) -> String {
    let after_open = content
        .strip_prefix("---\r\n")
        .or_else(|| content.strip_prefix("---\n"));
    let Some(after_open) = after_open else {
        return content.to_string();
    };
    let Some(close) = after_open.find("\n---") else {
        return content.to_string();
    };
    let frontmatter = &after_open[..close];
    let lines: Vec<&str> =
        frontmatter.split('\n').map(|line| line.strip_suffix('\r').unwrap_or(line)).collect();
    let mut flow: Option<FlowState> = None;
    let mut result: Vec<String> = Vec::new();
    for line in lines {
        if let Some(state) = flow.take() {
            let (status, next) = scan_flow(line, &state);
            if status == FlowStatus::Open {
                flow = next;
            }
            result.push(line.to_string());
            continue;
        }
        let trimmed = line.trim();
        if trimmed.starts_with('#')
            || trimmed.is_empty()
            || line.chars().next().is_some_and(char::is_whitespace)
        {
            result.push(line.to_string());
            continue;
        }
        let Some((key, value)) = split_sanitize_entry(line) else {
            result.push(line.to_string());
            continue;
        };
        let value = value.trim();
        if value.is_empty() || value.starts_with('"') || value.starts_with('\'') {
            result.push(line.to_string());
            continue;
        }
        if value.starts_with('[') || value.starts_with('{') {
            let (status, state) = scan_flow(value, &FlowState { stack: Vec::new(), quote: None });
            if status == FlowStatus::Open {
                flow = state;
            }
            if status != FlowStatus::Trailing {
                result.push(line.to_string());
                continue;
            }
            result.push(format!("{key}: |-"));
            result.push(format!("  {value}"));
            continue;
        }
        if !value.contains(':') || is_valid_yaml(line) {
            result.push(line.to_string());
            continue;
        }
        result.push(format!("{key}: |-"));
        result.push(format!("  {value}"));
    }
    let joined = result.join("\n");
    content.replacen(frontmatter, &joined, 1)
}

fn split_sanitize_entry(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return None;
    }
    let mut index = 1;
    while index < bytes.len() && (bytes[index].is_ascii_alphanumeric() || bytes[index] == b'_') {
        index += 1;
    }
    let key = &line[..index];
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    if bytes.get(index) != Some(&b':') {
        return None;
    }
    index += 1;
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    Some((key, &line[index..]))
}

fn is_valid_yaml(line: &str) -> bool {
    parse_yaml_document(line).is_ok()
}

fn scan_flow(text: &str, state: &FlowState) -> (FlowStatus, Option<FlowState>) {
    let chars: Vec<char> = text.chars().collect();
    let mut stack = state.stack.clone();
    let mut quote = state.quote;
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if quote == Some('"') {
            if ch == '\\' {
                index += 2;
                continue;
            }
            if ch == '"' {
                quote = None;
            }
            index += 1;
            continue;
        }
        if quote == Some('\'') {
            if ch == '\'' {
                if chars.get(index + 1) == Some(&'\'') {
                    index += 2;
                    continue;
                }
                quote = None;
            }
            index += 1;
            continue;
        }
        if (ch == '"' || ch == '\'')
            && (index == 0
                || chars
                    .get(index - 1)
                    .is_some_and(|prev| prev.is_whitespace() || matches!(prev, '[' | '{' | ',' | ':')))
        {
            quote = Some(ch);
            index += 1;
            continue;
        }
        if ch == '#' && (index == 0 || chars[index - 1].is_whitespace()) {
            break;
        }
        if ch == '[' {
            stack.push(']');
            index += 1;
            continue;
        }
        if ch == '{' {
            stack.push('}');
            index += 1;
            continue;
        }
        if ch == ']' || ch == '}' {
            if stack.last() != Some(&ch) {
                return (FlowStatus::Invalid, None);
            }
            stack.pop();
            if stack.is_empty() {
                let rest: String = chars[index + 1..].iter().collect();
                let rest = rest.trim();
                if rest.is_empty() || rest.starts_with('#') {
                    return (FlowStatus::Closed, None);
                }
                return (FlowStatus::Trailing, None);
            }
        }
        index += 1;
    }
    (FlowStatus::Open, Some(FlowState { stack, quote }))
}

// ---- SkillFile ------------------------------------------------------------

fn boolean_value(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(value) => Some(*value),
        Value::Number(number) => {
            let value = number.as_f64()?;
            if value == 1.0 {
                Some(true)
            } else if value == 0.0 {
                Some(false)
            } else {
                None
            }
        }
        Value::String(value) => {
            let normalized = value.trim().to_lowercase();
            match normalized.as_str() {
                "true" | "yes" | "on" | "1" => Some(true),
                "false" | "no" | "off" | "0" => Some(false),
                _ => None,
            }
        }
        _ => None,
    }
}

fn metadata_boolean(metadata: Option<&Value>, key: &str) -> Option<bool> {
    let metadata = metadata?;
    let object = metadata.as_object()?;
    boolean_value(object.get(key)?)
}

struct DecodedFrontmatter {
    name: Option<String>,
    description: Option<String>,
    metadata: Option<Value>,
    disable_model_invocation: Option<Value>,
}

fn decode_frontmatter(data: &Value) -> Result<DecodedFrontmatter, String> {
    let object = data.as_object().ok_or_else(|| "frontmatter must be a mapping".to_string())?;
    let string_field = |key: &str| -> Result<Option<String>, String> {
        match object.get(key) {
            None => Ok(None),
            Some(Value::String(value)) => Ok(Some(value.clone())),
            Some(_) => Err(format!("{key} must be a string")),
        }
    };
    Ok(DecodedFrontmatter {
        name: string_field("name")?,
        description: string_field("description")?,
        metadata: object.get("metadata").cloned(),
        disable_model_invocation: object.get("disable-model-invocation").cloned(),
    })
}

fn paths_equal(left: &str, right: &str) -> bool {
    lexical_normalize(Path::new(left)) == lexical_normalize(Path::new(right))
}

/// `SkillFile.parse`: derive a skill from one markdown file.
pub fn parse(directory: &str, filepath: &str, content: &str) -> SkillFileParseResult {
    let Some(markdown) = parse_option(content) else {
        return SkillFileParseResult::SkippedMarkdown;
    };
    let frontmatter = match decode_frontmatter(&markdown.data) {
        Ok(frontmatter) => frontmatter,
        Err(issue) => return SkillFileParseResult::SkippedFrontmatter(issue),
    };
    let file_dir = dirname(filepath);
    let file_name = basename(filepath, None);
    let id = if paths_equal(&file_dir, directory) && file_name != "SKILL.md" {
        basename(filepath, Some(".md"))
    } else {
        basename(&file_dir, None)
    };
    let opencode_autoinvoke = metadata_boolean(frontmatter.metadata.as_ref(), "opencode/autoinvoke");
    let disable_model_invocation = frontmatter
        .disable_model_invocation
        .as_ref()
        .and_then(boolean_value);
    let autoinvoke = opencode_autoinvoke
        .or_else(|| if disable_model_invocation == Some(true) { Some(false) } else { None });
    let name = frontmatter.name.unwrap_or_else(|| id.clone());
    SkillFileParseResult::Parsed(SkillInfo {
        id,
        name,
        description: frontmatter.description,
        autoinvoke,
        path: filepath.to_string(),
        content: markdown.content,
    })
}

// ---- YAML subset parser ---------------------------------------------------

struct FlowParser {
    chars: Vec<char>,
    pos: usize,
}

impl FlowParser {
    fn new(text: &str) -> Self {
        Self { chars: text.chars().collect(), pos: 0 }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn at_end(&self) -> bool {
        self.pos >= self.chars.len()
    }

    fn skip_ws_and_comments(&mut self) {
        while let Some(ch) = self.peek() {
            if ch.is_whitespace() {
                self.pos += 1;
            } else if ch == '#' {
                while let Some(comment) = self.peek() {
                    if comment == '\n' {
                        break;
                    }
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<Value, FlowError> {
        self.skip_ws_and_comments();
        let Some(ch) = self.peek() else {
            return Err(FlowError::Incomplete);
        };
        match ch {
            '[' => self.parse_sequence(),
            '{' => self.parse_map(),
            '"' => self.parse_double_quoted().map(Value::String),
            '\'' => self.parse_single_quoted().map(Value::String),
            _ => self.parse_plain_scalar().map(|value| infer_scalar(&value)),
        }
    }

    fn parse_sequence(&mut self) -> Result<Value, FlowError> {
        self.pos += 1;
        self.skip_ws_and_comments();
        match self.peek() {
            None => return Err(FlowError::Incomplete),
            Some(']') => {
                self.pos += 1;
                return Ok(Value::Array(Vec::new()));
            }
            Some(_) => {}
        }
        let mut items = Vec::new();
        loop {
            items.push(self.parse_value()?);
            self.skip_ws_and_comments();
            match self.peek() {
                None => return Err(FlowError::Incomplete),
                Some(',') => {
                    self.pos += 1;
                    self.skip_ws_and_comments();
                    match self.peek() {
                        None => return Err(FlowError::Incomplete),
                        Some(']') => {
                            self.pos += 1;
                            break;
                        }
                        Some(_) => continue,
                    }
                }
                Some(']') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(FlowError::Invalid),
            }
        }
        Ok(Value::Array(items))
    }

    fn parse_map(&mut self) -> Result<Value, FlowError> {
        self.pos += 1;
        self.skip_ws_and_comments();
        match self.peek() {
            None => return Err(FlowError::Incomplete),
            Some('}') => {
                self.pos += 1;
                return Ok(Value::Object(Map::new()));
            }
            Some(_) => {}
        }
        let mut map = Map::new();
        loop {
            self.skip_ws_and_comments();
            let key = match self.peek() {
                None => return Err(FlowError::Incomplete),
                Some('"') => self.parse_double_quoted()?,
                Some('\'') => self.parse_single_quoted()?,
                Some(_) => self.parse_plain_key()?,
            };
            self.skip_ws_and_comments();
            match self.peek() {
                None => return Err(FlowError::Incomplete),
                Some(':') => self.pos += 1,
                Some(_) => return Err(FlowError::Invalid),
            }
            self.skip_ws_and_comments();
            let value = match self.peek() {
                None => return Err(FlowError::Incomplete),
                Some(',') | Some('}') => Value::Null,
                Some(_) => self.parse_value()?,
            };
            if map.contains_key(&key) {
                return Err(FlowError::Invalid);
            }
            map.insert(key, value);
            self.skip_ws_and_comments();
            match self.peek() {
                None => return Err(FlowError::Incomplete),
                Some(',') => {
                    self.pos += 1;
                    self.skip_ws_and_comments();
                    match self.peek() {
                        None => return Err(FlowError::Incomplete),
                        Some('}') => {
                            self.pos += 1;
                            break;
                        }
                        Some(_) => continue,
                    }
                }
                Some('}') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(FlowError::Invalid),
            }
        }
        Ok(Value::Object(map))
    }

    fn parse_plain_key(&mut self) -> Result<String, FlowError> {
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if matches!(ch, ':' | ',' | '}' | ']' | '[' | '{' | '\n') {
                break;
            }
            self.pos += 1;
        }
        let raw: String = self.chars[start..self.pos].iter().collect();
        let key = raw.trim();
        if key.is_empty() {
            return Err(FlowError::Invalid);
        }
        Ok(key.to_string())
    }

    fn parse_plain_scalar(&mut self) -> Result<String, FlowError> {
        let start = self.pos;
        let mut last_was_space = true;
        while let Some(ch) = self.peek() {
            if matches!(ch, ',' | ']' | '}' | '[' | '{' | '\n') {
                break;
            }
            if ch == '#' && last_was_space {
                break;
            }
            last_was_space = ch.is_whitespace();
            self.pos += 1;
        }
        let raw: String = self.chars[start..self.pos].iter().collect();
        let value = raw.trim();
        if value.is_empty() {
            return Err(FlowError::Invalid);
        }
        if value.contains(": ") || value.contains(":\t") {
            return Err(FlowError::Invalid);
        }
        Ok(value.to_string())
    }

    fn parse_double_quoted(&mut self) -> Result<String, FlowError> {
        self.pos += 1;
        let mut out = String::new();
        loop {
            let Some(ch) = self.peek() else {
                return Err(FlowError::Incomplete);
            };
            self.pos += 1;
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let Some(escaped) = self.peek() else {
                        return Err(FlowError::Incomplete);
                    };
                    self.pos += 1;
                    match escaped {
                        '0' => out.push('\0'),
                        'a' => out.push('\u{07}'),
                        'b' => out.push('\u{08}'),
                        't' | '\t' => out.push('\t'),
                        'n' => out.push('\n'),
                        'v' => out.push('\u{0b}'),
                        'f' => out.push('\u{0c}'),
                        'r' => out.push('\r'),
                        'e' => out.push('\u{1b}'),
                        ' ' => out.push(' '),
                        '"' => out.push('"'),
                        '/' => out.push('/'),
                        '\\' => out.push('\\'),
                        'N' => out.push('\u{85}'),
                        '_' => out.push('\u{a0}'),
                        'L' => out.push('\u{2028}'),
                        'P' => out.push('\u{2029}'),
                        'x' => out.push(self.read_hex_escape(2)?),
                        'u' => out.push(self.read_hex_escape(4)?),
                        'U' => out.push(self.read_hex_escape(8)?),
                        '\n' => {
                            while let Some(next) = self.peek() {
                                if next == ' ' || next == '\t' {
                                    self.pos += 1;
                                } else {
                                    break;
                                }
                            }
                        }
                        _ => return Err(FlowError::Invalid),
                    }
                }
                _ => out.push(ch),
            }
        }
    }

    fn read_hex_escape(&mut self, digits: usize) -> Result<char, FlowError> {
        let mut value: u32 = 0;
        for _ in 0..digits {
            let Some(ch) = self.peek() else {
                return Err(FlowError::Incomplete);
            };
            let digit = ch.to_digit(16).ok_or(FlowError::Invalid)?;
            value = (value << 4) | digit;
            self.pos += 1;
        }
        char::from_u32(value).ok_or(FlowError::Invalid)
    }

    fn parse_single_quoted(&mut self) -> Result<String, FlowError> {
        self.pos += 1;
        let mut out = String::new();
        loop {
            let Some(ch) = self.peek() else {
                return Err(FlowError::Incomplete);
            };
            self.pos += 1;
            if ch == '\'' {
                if self.peek() == Some('\'') {
                    self.pos += 1;
                    out.push('\'');
                    continue;
                }
                return Ok(out);
            }
            out.push(ch);
        }
    }
}

fn parse_flow_document(text: &str) -> Result<Value, FlowError> {
    let mut parser = FlowParser::new(text);
    let value = parser.parse_value()?;
    parser.skip_ws_and_comments();
    if !parser.at_end() {
        return Err(FlowError::Invalid);
    }
    Ok(value)
}

fn parse_quoted_scalar(text: &str) -> Result<String, YamlError> {
    let mut parser = FlowParser::new(text);
    let value = match parser.peek() {
        Some('"') => parser.parse_double_quoted(),
        Some('\'') => parser.parse_single_quoted(),
        _ => return Err(YamlError),
    }
    .map_err(|_| YamlError)?;
    parser.skip_ws_and_comments();
    if !parser.at_end() {
        return Err(YamlError);
    }
    Ok(value)
}

fn find_comment_start(text: &str) -> Option<usize> {
    let mut previous_whitespace = true;
    for (index, ch) in text.char_indices() {
        if ch == '#' && previous_whitespace {
            return Some(index);
        }
        previous_whitespace = ch.is_whitespace();
    }
    None
}

fn is_integer_literal(value: &str) -> bool {
    let bytes = value.as_bytes();
    let digits = match bytes.first() {
        Some(b'+') | Some(b'-') => &bytes[1..],
        _ => bytes,
    };
    !digits.is_empty() && digits.iter().all(u8::is_ascii_digit)
}

fn is_float_literal(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut has_digit = false;
    let mut has_dot_or_exp = false;
    for (index, &byte) in bytes.iter().enumerate() {
        match byte {
            b'0'..=b'9' => has_digit = true,
            b'.' => has_dot_or_exp = true,
            b'e' | b'E' => {
                if !has_digit {
                    return false;
                }
                has_dot_or_exp = true;
            }
            b'+' | b'-' => {
                if index != 0 && !matches!(bytes[index - 1], b'e' | b'E') {
                    return false;
                }
            }
            _ => return false,
        }
    }
    has_digit && has_dot_or_exp
}

fn infer_scalar(value: &str) -> Value {
    match value {
        "" | "~" | "null" | "Null" | "NULL" => return Value::Null,
        "true" | "True" | "TRUE" => return Value::Bool(true),
        "false" | "False" | "FALSE" => return Value::Bool(false),
        _ => {}
    }
    if is_integer_literal(value) {
        if let Ok(number) = value.parse::<i64>() {
            return Value::Number(Number::from(number));
        }
    }
    if is_float_literal(value) {
        if let Ok(number) = value.parse::<f64>() {
            if let Some(number) = Number::from_f64(number) {
                return Value::Number(number);
            }
        }
    }
    Value::String(value.to_string())
}

fn parse_scalar(text: &str) -> Result<Value, YamlError> {
    let trimmed = text.trim();
    if trimmed.starts_with('"') || trimmed.starts_with('\'') {
        return parse_quoted_scalar(trimmed).map(Value::String);
    }
    let mut value = trimmed;
    if let Some(index) = find_comment_start(value) {
        value = value[..index].trim_end();
    }
    if value.is_empty() {
        return Ok(Value::Null);
    }
    if value.contains(": ") || value.contains(":\t") || value.ends_with(':') {
        return Err(YamlError);
    }
    let first = value.chars().next().unwrap();
    if matches!(
        first,
        '[' | ']' | '{' | '}' | ',' | '&' | '*' | '!' | '|' | '>' | '%' | '@' | '`'
    ) {
        return Err(YamlError);
    }
    Ok(infer_scalar(value))
}

/// Split `key: value` at the first mapping colon (followed by whitespace or
/// the end of the line).
fn split_mapping_entry_opt(text: &str) -> Option<(&str, &str)> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if bytes[0] == b'"' || bytes[0] == b'\'' {
        let quote = bytes[0];
        let mut index = 1;
        while index < bytes.len() {
            let byte = bytes[index];
            if quote == b'"' && byte == b'\\' {
                index += 2;
                continue;
            }
            if byte == quote {
                if quote == b'\'' && bytes.get(index + 1) == Some(&b'\'') {
                    index += 2;
                    continue;
                }
                let end = index + 1;
                let rest = text[end..].trim_start();
                let after_colon = rest.strip_prefix(':')?;
                return Some((&text[..end], after_colon));
            }
            index += 1;
        }
        return None;
    }
    let mut previous_whitespace = true;
    for (index, ch) in text.char_indices() {
        if ch == '#' && previous_whitespace {
            return None;
        }
        if ch == ':' {
            let next = text[index + 1..].chars().next();
            if next.is_none() || next.is_some_and(char::is_whitespace) {
                return Some((&text[..index], &text[index + 1..]));
            }
        }
        previous_whitespace = ch.is_whitespace();
    }
    None
}

fn split_mapping_entry(text: &str) -> Result<(&str, &str), YamlError> {
    split_mapping_entry_opt(text).ok_or(YamlError)
}

fn parse_key(raw: &str) -> Result<String, YamlError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(YamlError);
    }
    if trimmed.starts_with('"') || trimmed.starts_with('\'') {
        let mut parser = FlowParser::new(trimmed);
        let value = if trimmed.starts_with('"') {
            parser.parse_double_quoted()
        } else {
            parser.parse_single_quoted()
        }
        .map_err(|_| YamlError)?;
        parser.skip_ws_and_comments();
        if !parser.at_end() {
            return Err(YamlError);
        }
        return Ok(value);
    }
    if trimmed.contains(": ") || trimmed.ends_with(':') {
        return Err(YamlError);
    }
    Ok(trimmed.to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Chomp {
    Clip,
    Strip,
    Keep,
}

fn fold_lines(lines: &[String]) -> String {
    let mut out = String::new();
    for line in lines {
        if line.is_empty() {
            out.push('\n');
        } else {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push(' ');
            }
            out.push_str(line);
        }
    }
    out
}

struct YamlParser<'a> {
    lines: Vec<&'a str>,
    index: usize,
}

impl<'a> YamlParser<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            lines: source
                .split('\n')
                .map(|line| line.strip_suffix('\r').unwrap_or(line))
                .collect(),
            index: 0,
        }
    }

    /// The next line that isn't blank or a comment: `(line index, indent,
    /// text from the first non-space)`.
    fn peek(&self) -> Result<Option<(usize, usize, &'a str)>, YamlError> {
        let mut index = self.index;
        while index < self.lines.len() {
            let line = self.lines[index];
            let trimmed = line.trim_start_matches(' ');
            if trimmed.starts_with('\t') {
                return Err(YamlError);
            }
            if trimmed.trim().is_empty() || trimmed.starts_with('#') {
                index += 1;
                continue;
            }
            let indent = line.len() - trimmed.len();
            return Ok(Some((index, indent, trimmed)));
        }
        Ok(None)
    }

    fn parse_document(&mut self) -> Result<Value, YamlError> {
        let Some((index, indent, text)) = self.peek()? else {
            return Ok(Value::Object(Map::new()));
        };
        if indent != 0 {
            return Err(YamlError);
        }
        let value = if text == "-" || text.starts_with("- ") {
            self.parse_sequence(0)?
        } else if split_mapping_entry_opt(text).is_some() {
            Value::Object(self.parse_mapping(0)?)
        } else {
            self.index = index + 1;
            parse_scalar(text)?
        };
        if self.peek()?.is_some() {
            return Err(YamlError);
        }
        Ok(value)
    }

    fn parse_node(&mut self, indent: usize) -> Result<Value, YamlError> {
        let Some((index, line_indent, text)) = self.peek()? else {
            return Ok(Value::Null);
        };
        if line_indent != indent {
            return Err(YamlError);
        }
        if text == "-" || text.starts_with("- ") {
            return self.parse_sequence(indent);
        }
        if text.starts_with('|') || text.starts_with('>') {
            self.index = index + 1;
            return self.parse_block_scalar(text.trim_end(), indent);
        }
        if split_mapping_entry_opt(text).is_some() {
            return self.parse_mapping(indent).map(Value::Object);
        }
        self.index = index + 1;
        parse_scalar(text)
    }

    fn parse_mapping(&mut self, indent: usize) -> Result<Map<String, Value>, YamlError> {
        let mut map = Map::new();
        loop {
            let Some((line_index, line_indent, text)) = self.peek()? else {
                break;
            };
            if line_indent < indent {
                break;
            }
            if line_indent > indent {
                return Err(YamlError);
            }
            if text == "-" || text.starts_with("- ") {
                return Err(YamlError);
            }
            let (key_raw, rest) = split_mapping_entry(text)?;
            let key = parse_key(key_raw)?;
            self.index = line_index + 1;
            let value = self.parse_mapping_value(rest, indent)?;
            if map.contains_key(&key) {
                return Err(YamlError);
            }
            map.insert(key, value);
        }
        Ok(map)
    }

    fn parse_mapping_value(&mut self, rest: &str, parent_indent: usize) -> Result<Value, YamlError> {
        let rest = rest.trim_start();
        let trimmed = rest.trim_end();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            if let Some((_, next_indent, _)) = self.peek()? {
                if next_indent > parent_indent {
                    return self.parse_node(next_indent);
                }
            }
            return Ok(Value::Null);
        }
        if trimmed.starts_with('|') || trimmed.starts_with('>') {
            return self.parse_block_scalar(trimmed, parent_indent);
        }
        if trimmed.starts_with('[') || trimmed.starts_with('{') {
            return self.parse_flow_value(trimmed);
        }
        parse_scalar(trimmed)
    }

    fn parse_sequence(&mut self, indent: usize) -> Result<Value, YamlError> {
        let mut items = Vec::new();
        loop {
            let Some((line_index, line_indent, text)) = self.peek()? else {
                break;
            };
            if line_indent < indent {
                break;
            }
            if line_indent > indent {
                return Err(YamlError);
            }
            if !(text == "-" || text.starts_with("- ")) {
                break;
            }
            let rest = text[1..].trim_start();
            self.index = line_index + 1;
            if rest.is_empty() || rest.starts_with('#') {
                match self.peek()? {
                    Some((_, next_indent, _)) if next_indent > indent => {
                        items.push(self.parse_node(next_indent)?);
                    }
                    _ => items.push(Value::Null),
                }
            } else if rest.starts_with('|') || rest.starts_with('>') {
                items.push(self.parse_block_scalar(rest.trim_end(), indent)?);
            } else if rest.starts_with('[') || rest.starts_with('{') {
                items.push(self.parse_flow_value(rest)?);
            } else if let Some((key_raw, value_raw)) = split_mapping_entry_opt(rest) {
                let mut map = Map::new();
                let key = parse_key(key_raw)?;
                let value_trimmed = value_raw.trim();
                let value = if value_trimmed.is_empty() {
                    Value::Null
                } else if value_trimmed.starts_with('|') || value_trimmed.starts_with('>') {
                    self.parse_block_scalar(value_trimmed, indent)?
                } else {
                    parse_scalar(value_trimmed)?
                };
                map.insert(key, value);
                if let Some((_, next_indent, _)) = self.peek()? {
                    if next_indent > indent {
                        let extra = self.parse_mapping(next_indent)?;
                        for (key, value) in extra {
                            if map.contains_key(&key) {
                                return Err(YamlError);
                            }
                            map.insert(key, value);
                        }
                    }
                }
                items.push(Value::Object(map));
            } else {
                items.push(parse_scalar(rest)?);
            }
        }
        Ok(Value::Array(items))
    }

    fn parse_flow_value(&mut self, initial: &str) -> Result<Value, YamlError> {
        let mut text = initial.to_string();
        loop {
            match parse_flow_document(&text) {
                Ok(value) => return Ok(value),
                Err(FlowError::Incomplete) => {
                    if self.index >= self.lines.len() {
                        return Err(YamlError);
                    }
                    let next = self.lines[self.index];
                    self.index += 1;
                    text.push('\n');
                    text.push_str(next);
                }
                Err(FlowError::Invalid) => return Err(YamlError),
            }
        }
    }

    fn parse_block_scalar(&mut self, header: &str, parent_indent: usize) -> Result<Value, YamlError> {
        let chars: Vec<char> = header.chars().collect();
        let Some(&style) = chars.first() else {
            return Err(YamlError);
        };
        if style != '|' && style != '>' {
            return Err(YamlError);
        }
        let mut chomp = Chomp::Clip;
        let mut explicit_indent: Option<usize> = None;
        let mut pos = 1;
        while pos < chars.len() {
            let ch = chars[pos];
            if ch == '-' {
                chomp = Chomp::Strip;
                pos += 1;
            } else if ch == '+' {
                chomp = Chomp::Keep;
                pos += 1;
            } else if ch.is_ascii_digit() && ch != '0' {
                explicit_indent = Some((ch as u8 - b'0') as usize);
                pos += 1;
            } else if ch.is_whitespace() || ch == '#' {
                break;
            } else {
                return Err(YamlError);
            }
        }
        let rest: String = chars[pos..].iter().collect();
        let rest = rest.trim_start();
        if !rest.is_empty() && !rest.starts_with('#') {
            return Err(YamlError);
        }

        let mut scan = self.index;
        let mut first_indent: Option<usize> = None;
        while scan < self.lines.len() {
            let line = self.lines[scan];
            let trimmed = line.trim_start_matches(' ');
            if trimmed.trim().is_empty() {
                scan += 1;
                continue;
            }
            if trimmed.starts_with('\t') {
                return Err(YamlError);
            }
            first_indent = Some(line.len() - trimmed.len());
            break;
        }
        let Some(first_indent) = first_indent else {
            return Ok(Value::String(String::new()));
        };
        let content_indent = match explicit_indent {
            Some(offset) => parent_indent + offset,
            None => first_indent,
        };
        if content_indent <= parent_indent || first_indent < content_indent {
            return Ok(Value::String(String::new()));
        }
        let mut raw: Vec<String> = Vec::new();
        while self.index < self.lines.len() {
            let line = self.lines[self.index];
            let trimmed = line.trim_start_matches(' ');
            if trimmed.trim().is_empty() {
                raw.push(String::new());
                self.index += 1;
                continue;
            }
            let indent = line.len() - trimmed.len();
            if indent < content_indent {
                break;
            }
            raw.push(line[content_indent..].to_string());
            self.index += 1;
        }
        if raw.is_empty() {
            return Ok(Value::String(String::new()));
        }
        let mut text = if style == '>' { fold_lines(&raw) } else { raw.join("\n") };
        match chomp {
            Chomp::Strip => Ok(Value::String(text.trim_end_matches('\n').to_string())),
            Chomp::Clip => {
                let trimmed = text.trim_end_matches('\n');
                if trimmed.is_empty() {
                    Ok(Value::String(String::new()))
                } else {
                    Ok(Value::String(format!("{trimmed}\n")))
                }
            }
            Chomp::Keep => {
                text.push('\n');
                Ok(Value::String(text))
            }
        }
    }
}

fn parse_yaml_document(source: &str) -> Result<Value, YamlError> {
    YamlParser::new(source).parse_document()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_disable_model_invocation_as_autoinvoke() {
        let parse_case = |frontmatter: &str| {
            parse(
                "/repo/skills",
                "/repo/skills/deploy/SKILL.md",
                &format!("---\n{frontmatter}\n---\n# deploy"),
            )
        };
        assert_eq!(
            parse_case("disable-model-invocation: true").skill().unwrap().autoinvoke,
            Some(false)
        );
        assert_eq!(
            parse_case("disable-model-invocation: yes").skill().unwrap().autoinvoke,
            Some(false)
        );
        assert_eq!(parse_case("disable-model-invocation: false").skill().unwrap().autoinvoke, None);
        assert_eq!(parse_case("disable-model-invocation: maybe").skill().unwrap().autoinvoke, None);
        assert_eq!(
            parse_case("disable-model-invocation: true\nmetadata:\n  opencode/autoinvoke: true")
                .skill()
                .unwrap()
                .autoinvoke,
            Some(true)
        );
    }

    #[test]
    fn parses_root_and_nested_skill_ids_and_metadata_flags() {
        let directory = "/repo/skills";
        assert_eq!(
            parse(
                directory,
                "/repo/skills/manual/SKILL.md",
                "---\nname: Manual\ndescription: Manual only\nmetadata:\n  opencode/autoinvoke: false\n---\n# manual",
            ),
            SkillFileParseResult::Parsed(SkillInfo {
                id: "manual".to_string(),
                name: "Manual".to_string(),
                description: Some("Manual only".to_string()),
                autoinvoke: Some(false),
                path: "/repo/skills/manual/SKILL.md".to_string(),
                content: "# manual".to_string(),
            })
        );
        let flat = parse(directory, "/repo/skills/foo.md", "# foo").skill().unwrap();
        assert_eq!(flat.id, "foo");
        assert_eq!(flat.name, "foo");
        assert_eq!(flat.content, "# foo");
        let nested = parse("/repo/skills/manual", "/repo/skills/manual/SKILL.md", "# manual")
            .skill()
            .unwrap();
        assert_eq!(nested.id, "manual");
        assert_eq!(nested.name, "manual");
        assert_eq!(
            parse(directory, "/repo/skills/broken.md", "---\ndescription: foo: bar\nmetadata: [\n---\n# broken"),
            SkillFileParseResult::SkippedMarkdown
        );
    }

    #[test]
    fn skips_frontmatter_with_the_wrong_field_types() {
        assert_eq!(
            parse("/repo/skills", "/repo/skills/a/SKILL.md", "---\nname: 123\n---\n# a"),
            SkillFileParseResult::SkippedFrontmatter("name must be a string".to_string())
        );
        assert_eq!(
            parse("/repo/skills", "/repo/skills/a/SKILL.md", "---\n- a\n- b\n---\n# a")
                .skipped_reason(),
            Some("frontmatter")
        );
    }

    #[test]
    fn sanitizes_unquoted_colons_in_frontmatter_values() {
        let parsed = parse(
            "/repo/skills",
            "/repo/skills/a/SKILL.md",
            "---\ndescription: foo: bar\nname: A\n---\n# a",
        )
        .skill()
        .unwrap();
        assert_eq!(parsed.description.as_deref(), Some("foo: bar"));
        assert_eq!(parsed.name, "A");
        assert_eq!(parsed.content, "# a");
    }

    #[test]
    fn parses_quoted_block_and_flow_yaml_values() {
        let parsed = parse(
            "/repo/skills",
            "/repo/skills/a/SKILL.md",
            "---\nname: \"Quoted: Name\"\ndescription: |\n  First line\n  Second line\nmetadata:\n  opencode/autoinvoke: \"on\"\n  tags: [a, b]\n---\n# a",
        )
        .skill()
        .unwrap();
        assert_eq!(parsed.name, "Quoted: Name");
        assert_eq!(parsed.description.as_deref(), Some("First line\nSecond line\n"));
        assert_eq!(parsed.autoinvoke, Some(true));

        let data = parse_yaml_document("metadata: {opencode/autoinvoke: 0}").unwrap();
        assert_eq!(data["metadata"]["opencode/autoinvoke"], Value::from(0));
        let data = parse_yaml_document("description: >-\n  folded\n  text\n").unwrap();
        assert_eq!(data["description"], Value::from("folded text"));
    }

    #[test]
    fn rejects_invalid_yaml_the_way_gray_matter_does() {
        assert!(parse_yaml_document("description: foo: bar").is_err());
        assert!(parse_yaml_document("metadata: [").is_err());
        assert!(parse_yaml_document("a: 1\na: 2").is_err());
        assert!(parse_yaml_document("a:\n  b: 1\n c: 2").is_err());
        assert!(parse_yaml_document("a: 'unterminated").is_err());
    }

    #[test]
    fn keeps_bom_stripped_content_without_frontmatter() {
        let markdown = parse_option("\u{feff}# just markdown").unwrap();
        assert_eq!(markdown.content, "# just markdown");
        assert_eq!(markdown.data, Value::Object(Map::new()));
        let markdown = parse_option("---\nname: x\n---\n\n# body").unwrap();
        assert_eq!(markdown.content, "# body");
        assert_eq!(markdown.data["name"], Value::from("x"));
    }
}
