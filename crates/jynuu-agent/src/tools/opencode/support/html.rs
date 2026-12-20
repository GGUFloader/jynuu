//! Port of `htmlparser2@8.0.2` (`lib/Tokenizer.js` and `lib/Parser.js`) in
//! HTML mode, which is what OpenCode's `html-markdown.ts` and
//! `extractTextFromHTML` parse with.
//!
//! The tokenizer states, entity decoding and the parser's stack rules
//! (`openImpliesClose`, void elements, foreign context) follow the JavaScript
//! source line by line. The whole input is parsed as one buffer; the
//! TypeScript caller feeds 64 KiB chunks to the same state machine, which only
//! splits text callbacks and leaves the emitted tags and text identical.

use super::entities::{determine_branch, from_code_point, replace_code_point, HTML_TREE, VALUE_LENGTH};

/// Attributes of an open tag, lowercased, first occurrence wins.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Attrs {
    entries: Vec<(String, String)>,
}

impl Attrs {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    fn insert(&mut self, name: String, value: String) {
        if !self.entries.iter().any(|(key, _)| *key == name) {
            self.entries.push((name, value));
        }
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.entries.iter().find(|(key, _)| key == name).map(|(_, value)| value.as_str())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|(key, _)| key == name)
    }
}

/// Callbacks the markdown converter and the text extractor consume.
pub trait HtmlSink {
    fn on_open_tag(&mut self, name: &str, attrs: &Attrs);
    fn on_text(&mut self, text: &str);
    fn on_close_tag(&mut self, name: &str, implied: bool);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Text,
    BeforeTagName,
    InTagName,
    InSelfClosingTag,
    BeforeClosingTagName,
    InClosingTagName,
    AfterClosingTagName,
    BeforeAttributeName,
    InAttributeName,
    AfterAttributeName,
    BeforeAttributeValue,
    InAttributeValueDq,
    InAttributeValueSq,
    InAttributeValueNq,
    BeforeDeclaration,
    InDeclaration,
    InProcessingInstruction,
    BeforeComment,
    CdataSequence,
    InSpecialComment,
    InCommentLike,
    BeforeSpecialS,
    SpecialStartSequence,
    InSpecialTag,
    BeforeEntity,
    BeforeNumericEntity,
    InNamedEntity,
    InNumericEntity,
    InHexEntity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuoteType {
    NoValue,
    Unquoted,
    Single,
    Double,
}

const CDATA: &[u8] = b"CDATA[";
const CDATA_END: &[u8] = b"]]>";
const COMMENT_END: &[u8] = b"-->";
const SCRIPT_END: &[u8] = b"</script";
const STYLE_END: &[u8] = b"</style";
const TITLE_END: &[u8] = b"</title";

const VOID_ELEMENTS: &[&str] = &[
    "area", "base", "basefont", "br", "col", "command", "embed", "frame", "hr", "img", "input",
    "isindex", "keygen", "link", "meta", "param", "source", "track", "wbr",
];

const FORM_TAGS: &[&str] = &["input", "option", "optgroup", "select", "button", "datalist", "textarea"];
const P_TAG: &[&str] = &["p"];
const TABLE_SECTION_TAGS: &[&str] = &["thead", "tbody"];
const DDT_TAGS: &[&str] = &["dd", "dt"];
const RTP_TAGS: &[&str] = &["rt", "rp"];
const P_BLOCK_TAGS: &[&str] = &[
    "address",
    "article",
    "aside",
    "blockquote",
    "details",
    "div",
    "dl",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "header",
    "hr",
    "main",
    "nav",
    "ol",
    "pre",
    "section",
    "table",
    "ul",
];

fn open_implies_close(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "tr" => &["tr", "th", "td"],
        "th" => &["th"],
        "td" => &["thead", "th", "td"],
        "body" => &["head", "link", "script"],
        "li" => &["li"],
        "p" => P_TAG,
        "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => P_TAG,
        "select" | "input" | "output" | "button" | "datalist" | "textarea" => FORM_TAGS,
        "option" => &["option"],
        "optgroup" => &["optgroup", "option"],
        "dd" | "dt" => DDT_TAGS,
        "rt" | "rp" => RTP_TAGS,
        "tbody" | "tfoot" => TABLE_SECTION_TAGS,
        other if P_BLOCK_TAGS.contains(&other) => P_TAG,
        _ => return None,
    })
}

fn is_void_element(name: &str) -> bool {
    VOID_ELEMENTS.contains(&name)
}

fn is_foreign_context_element(name: &str) -> bool {
    matches!(name, "math" | "svg")
}

fn is_html_integration_element(name: &str) -> bool {
    matches!(
        name,
        "mi" | "mo" | "mn" | "ms" | "mtext" | "annotation-xml" | "foreignobject" | "desc" | "title"
    )
}

fn is_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\n' | '\t' | '\x0c' | '\r')
}

fn is_end_of_tag_section(c: char) -> bool {
    c == '/' || c == '>' || is_whitespace(c)
}

fn is_number(c: char) -> bool {
    c.is_ascii_digit()
}

fn is_ascii_alpha(c: char) -> bool {
    c.is_ascii_alphabetic()
}

fn is_hex_letter(c: char) -> bool {
    matches!(c, 'a'..='f' | 'A'..='F')
}

fn lower_code(c: char) -> u32 {
    (c as u32) | 0x20
}

struct Parser<'a, S: HtmlSink> {
    sink: &'a mut S,
    chars: Vec<char>,
    // Tokenizer state.
    state: State,
    section_start: isize,
    index: isize,
    base_state: State,
    is_special: bool,
    current_sequence: Option<&'static [u8]>,
    sequence_index: usize,
    trie_index: usize,
    trie_current: u16,
    entity_result: u64,
    entity_excess: usize,
    // Parser state.
    tagname: String,
    attribname: String,
    attribvalue: String,
    attribs: Option<Attrs>,
    stack: Vec<String>,
    foreign_context: Vec<bool>,
}

impl<'a, S: HtmlSink> Parser<'a, S> {
    fn len(&self) -> isize {
        self.chars.len() as isize
    }

    fn text_slice(&self, start: isize, end: isize) -> String {
        let len = self.len();
        let start = start.clamp(0, len) as usize;
        let end = end.clamp(0, len) as usize;
        if start >= end {
            return String::new();
        }
        self.chars[start..end].iter().collect()
    }

    fn fast_forward_to(&mut self, c: char) -> bool {
        let len = self.len();
        loop {
            self.index += 1;
            if self.index >= len {
                break;
            }
            if self.chars[self.index as usize] == c {
                return true;
            }
        }
        self.index = len - 1;
        false
    }

    // ---- Tokenizer -> Parser callbacks ------------------------------------

    fn on_text_range(&mut self, start: isize, end: isize) {
        let data = self.text_slice(start, end);
        self.sink.on_text(&data);
    }

    fn on_text_entity(&mut self, cp: u32) {
        let data = from_code_point(cp);
        self.sink.on_text(&data);
    }

    fn on_attribdata_range(&mut self, start: isize, end: isize) {
        let data = self.text_slice(start, end);
        self.attribvalue.push_str(&data);
    }

    fn on_attrib_entity(&mut self, cp: u32) {
        self.attribvalue.push_str(&from_code_point(cp));
    }

    fn on_open_tagname_range(&mut self, start: isize, end: isize) {
        let name = self.text_slice(start, end).to_lowercase();
        self.emit_open_tag(name);
    }

    fn emit_open_tag(&mut self, name: String) {
        self.tagname = name.clone();
        if let Some(implies) = open_implies_close(&name) {
            while let Some(top) = self.stack.last() {
                if implies.contains(&top.as_str()) {
                    let element = self.stack.pop().unwrap_or_default();
                    self.sink.on_close_tag(&element, true);
                } else {
                    break;
                }
            }
        }
        if !is_void_element(&name) {
            self.stack.push(name.clone());
            if is_foreign_context_element(&name) {
                self.foreign_context.push(true);
            } else if is_html_integration_element(&name) {
                self.foreign_context.push(false);
            }
        }
        self.attribs = Some(Attrs::new());
    }

    fn end_open_tag(&mut self, _is_implied: bool) {
        if let Some(attribs) = self.attribs.take() {
            self.sink.on_open_tag(&self.tagname, &attribs);
        }
        if is_void_element(&self.tagname) {
            self.sink.on_close_tag(&self.tagname, true);
        }
        self.tagname.clear();
    }

    fn on_opentagend(&mut self) {
        self.end_open_tag(false);
    }

    fn on_closetag_range(&mut self, start: isize, end: isize) {
        let name = self.text_slice(start, end).to_lowercase();
        if is_foreign_context_element(&name) || is_html_integration_element(&name) {
            self.foreign_context.pop();
        }
        if !is_void_element(&name) {
            if let Some(pos) = self.stack.iter().rposition(|open| *open == name) {
                let len = self.stack.len();
                for i in (pos..len).rev() {
                    let element = self.stack.pop().unwrap_or_default();
                    self.sink.on_close_tag(&element, i != pos);
                }
            } else if name == "p" {
                // Implicit open before close.
                self.emit_open_tag("p".to_string());
                self.close_current_tag(true);
            }
        } else if name == "br" {
            // We can't use emitOpenTag for implicit open, as `br` would be
            // implicitly closed.
            self.sink.on_open_tag("br", &Attrs::new());
            self.sink.on_close_tag("br", false);
        }
    }

    fn on_selfclosingtag(&mut self) {
        if self.foreign_context.last().copied().unwrap_or(false) {
            self.close_current_tag(false);
        } else {
            // Ignore the fact that the tag is self-closing.
            self.on_opentagend();
        }
    }

    fn close_current_tag(&mut self, is_open_implied: bool) {
        let name = self.tagname.clone();
        self.end_open_tag(is_open_implied);
        if self.stack.last().map(|open| *open == name).unwrap_or(false) {
            // If the opening tag isn't implied, the closing tag has to be implied.
            self.sink.on_close_tag(&name, !is_open_implied);
            self.stack.pop();
        }
    }

    fn on_attribname_range(&mut self, start: isize, end: isize) {
        let name = self.text_slice(start, end).to_lowercase();
        self.attribname = name;
    }

    fn on_attribend(&mut self, _quote: QuoteType) {
        if let Some(attribs) = self.attribs.as_mut() {
            if !attribs.contains(&self.attribname) {
                let name = self.attribname.clone();
                let value = std::mem::take(&mut self.attribvalue);
                attribs.insert(name, value);
            }
        }
        self.attribvalue.clear();
    }

    fn on_end(&mut self) {
        while let Some(name) = self.stack.pop() {
            self.sink.on_close_tag(&name, true);
        }
    }

    // ---- Tokenizer states -------------------------------------------------

    fn state_text(&mut self, c: char) {
        if c == '<' {
            if self.index > self.section_start {
                let (start, end) = (self.section_start, self.index);
                self.on_text_range(start, end);
            }
            self.state = State::BeforeTagName;
            self.section_start = self.index;
        } else if c == '&' {
            self.state = State::BeforeEntity;
        }
    }

    fn start_special(&mut self, sequence: &'static [u8], offset: usize) {
        self.is_special = true;
        self.current_sequence = Some(sequence);
        self.sequence_index = offset;
        self.state = State::SpecialStartSequence;
    }

    fn state_special_start_sequence(&mut self, c: char) {
        let sequence = self.current_sequence.unwrap_or(&[]);
        let is_end = self.sequence_index == sequence.len();
        let is_match = if is_end {
            is_end_of_tag_section(c)
        } else {
            lower_code(c) == sequence[self.sequence_index] as u32
        };
        if !is_match {
            self.is_special = false;
        } else if !is_end {
            self.sequence_index += 1;
            return;
        }
        self.sequence_index = 0;
        self.state = State::InTagName;
        self.state_in_tag_name(c);
    }

    fn state_in_special_tag(&mut self, c: char) {
        let sequence = self.current_sequence.unwrap_or(&[]);
        if self.sequence_index == sequence.len() {
            if c == '>' || is_whitespace(c) {
                let end_of_text = self.index - sequence.len() as isize;
                if self.section_start < end_of_text {
                    let actual_index = self.index;
                    self.index = end_of_text;
                    let start = self.section_start;
                    self.on_text_range(start, end_of_text);
                    self.index = actual_index;
                }
                self.is_special = false;
                self.section_start = end_of_text + 2;
                self.state_in_closing_tag_name(c);
                return;
            }
            self.sequence_index = 0;
        }
        if self.sequence_index < sequence.len() && lower_code(c) == sequence[self.sequence_index] as u32 {
            self.sequence_index += 1;
        } else if self.sequence_index == 0 {
            if sequence == TITLE_END {
                // We have to parse entities in <title> tags.
                if c == '&' {
                    self.state = State::BeforeEntity;
                }
            } else if self.fast_forward_to('<') {
                // Outside of <title> tags, we can fast-forward.
                self.sequence_index = 1;
            }
        } else {
            // If we see a `<`, set the sequence index to 1; useful for eg. `<</script>`.
            self.sequence_index = usize::from(c == '<');
        }
    }

    fn state_cdata_sequence(&mut self, c: char) {
        if c as u32 == CDATA[self.sequence_index] as u32 {
            self.sequence_index += 1;
            if self.sequence_index == CDATA.len() {
                self.state = State::InCommentLike;
                self.current_sequence = Some(CDATA_END);
                self.sequence_index = 0;
                self.section_start = self.index + 1;
            }
        } else {
            self.sequence_index = 0;
            self.state = State::InDeclaration;
            self.state_in_declaration(c);
        }
    }

    fn state_in_comment_like(&mut self, c: char) {
        let sequence = self.current_sequence.unwrap_or(&[]);
        if c as u32 == sequence[self.sequence_index] as u32 {
            self.sequence_index += 1;
            if self.sequence_index == sequence.len() {
                let (start, end) = (self.section_start, self.index);
                if sequence == CDATA_END {
                    self.on_cdata(start, end);
                } else {
                    self.on_comment(start, end);
                }
                self.sequence_index = 0;
                self.section_start = self.index + 1;
                self.state = State::Text;
            }
        } else if self.sequence_index == 0 {
            // Fast-forward to the first character of the sequence.
            if self.fast_forward_to(sequence[0] as char) {
                self.sequence_index = 1;
            }
        } else if c as u32 != sequence[self.sequence_index - 1] as u32 {
            // Allow long sequences, eg. --->, ]]]>.
            self.sequence_index = 0;
        }
    }

    fn state_before_tag_name(&mut self, c: char) {
        if c == '!' {
            self.state = State::BeforeDeclaration;
            self.section_start = self.index + 1;
        } else if c == '?' {
            self.state = State::InProcessingInstruction;
            self.section_start = self.index + 1;
        } else if is_ascii_alpha(c) {
            let lower = lower_code(c);
            self.section_start = self.index;
            if lower == TITLE_END[2] as u32 {
                self.start_special(TITLE_END, 3);
            } else if lower == SCRIPT_END[2] as u32 {
                self.state = State::BeforeSpecialS;
            } else {
                self.state = State::InTagName;
            }
        } else if c == '/' {
            self.state = State::BeforeClosingTagName;
        } else {
            self.state = State::Text;
            self.state_text(c);
        }
    }

    fn state_in_tag_name(&mut self, c: char) {
        if is_end_of_tag_section(c) {
            let (start, end) = (self.section_start, self.index);
            self.on_open_tagname_range(start, end);
            self.section_start = -1;
            self.state = State::BeforeAttributeName;
            self.state_before_attribute_name(c);
        }
    }

    fn state_before_closing_tag_name(&mut self, c: char) {
        if is_whitespace(c) {
            // Ignore.
        } else if c == '>' {
            self.state = State::Text;
        } else {
            self.state = if is_ascii_alpha(c) {
                State::InClosingTagName
            } else {
                State::InSpecialComment
            };
            self.section_start = self.index;
        }
    }

    fn state_in_closing_tag_name(&mut self, c: char) {
        if c == '>' || is_whitespace(c) {
            let (start, end) = (self.section_start, self.index);
            self.on_closetag_range(start, end);
            self.section_start = -1;
            self.state = State::AfterClosingTagName;
            self.state_after_closing_tag_name(c);
        }
    }

    fn state_after_closing_tag_name(&mut self, c: char) {
        // Skip everything until ">".
        if c == '>' || self.fast_forward_to('>') {
            self.state = State::Text;
            self.base_state = State::Text;
            self.section_start = self.index + 1;
        }
    }

    fn state_before_attribute_name(&mut self, c: char) {
        if c == '>' {
            self.on_opentagend();
            if self.is_special {
                self.state = State::InSpecialTag;
                self.sequence_index = 0;
            } else {
                self.state = State::Text;
            }
            self.base_state = self.state;
            self.section_start = self.index + 1;
        } else if c == '/' {
            self.state = State::InSelfClosingTag;
        } else if !is_whitespace(c) {
            self.state = State::InAttributeName;
            self.section_start = self.index;
        }
    }

    fn state_in_self_closing_tag(&mut self, c: char) {
        if c == '>' {
            self.on_selfclosingtag();
            self.state = State::Text;
            self.base_state = State::Text;
            self.section_start = self.index + 1;
            // Reset special state, in case of self-closing special tags.
            self.is_special = false;
        } else if !is_whitespace(c) {
            self.state = State::BeforeAttributeName;
            self.state_before_attribute_name(c);
        }
    }

    fn state_in_attribute_name(&mut self, c: char) {
        if c == '=' || is_end_of_tag_section(c) {
            let (start, end) = (self.section_start, self.index);
            self.on_attribname_range(start, end);
            self.section_start = -1;
            self.state = State::AfterAttributeName;
            self.state_after_attribute_name(c);
        }
    }

    fn state_after_attribute_name(&mut self, c: char) {
        if c == '=' {
            self.state = State::BeforeAttributeValue;
        } else if c == '/' || c == '>' {
            self.on_attribend(QuoteType::NoValue);
            self.state = State::BeforeAttributeName;
            self.state_before_attribute_name(c);
        } else if !is_whitespace(c) {
            self.on_attribend(QuoteType::NoValue);
            self.state = State::InAttributeName;
            self.section_start = self.index;
        }
    }

    fn state_before_attribute_value(&mut self, c: char) {
        if c == '"' {
            self.state = State::InAttributeValueDq;
            self.section_start = self.index + 1;
        } else if c == '\'' {
            self.state = State::InAttributeValueSq;
            self.section_start = self.index + 1;
        } else if !is_whitespace(c) {
            self.section_start = self.index;
            self.state = State::InAttributeValueNq;
            self.state_in_attribute_value_no_quotes(c);
        }
    }

    fn handle_in_attribute_value(&mut self, c: char, quote: char) {
        if c == quote {
            let (start, end) = (self.section_start, self.index);
            self.on_attribdata_range(start, end);
            self.section_start = -1;
            self.on_attribend(if quote == '"' { QuoteType::Double } else { QuoteType::Single });
            self.state = State::BeforeAttributeName;
        } else if c == '&' {
            self.base_state = self.state;
            self.state = State::BeforeEntity;
        }
    }

    fn state_in_attribute_value_double_quotes(&mut self, c: char) {
        self.handle_in_attribute_value(c, '"');
    }

    fn state_in_attribute_value_single_quotes(&mut self, c: char) {
        self.handle_in_attribute_value(c, '\'');
    }

    fn state_in_attribute_value_no_quotes(&mut self, c: char) {
        if is_whitespace(c) || c == '>' {
            let (start, end) = (self.section_start, self.index);
            self.on_attribdata_range(start, end);
            self.section_start = -1;
            self.on_attribend(QuoteType::Unquoted);
            self.state = State::BeforeAttributeName;
            self.state_before_attribute_name(c);
        } else if c == '&' {
            self.base_state = self.state;
            self.state = State::BeforeEntity;
        }
    }

    fn state_before_declaration(&mut self, c: char) {
        if c == '[' {
            self.state = State::CdataSequence;
            self.sequence_index = 0;
        } else {
            self.state = if c == '-' { State::BeforeComment } else { State::InDeclaration };
        }
    }

    fn state_in_declaration(&mut self, c: char) {
        if c == '>' || self.fast_forward_to('>') {
            let (start, end) = (self.section_start, self.index);
            self.on_declaration(start, end);
            self.state = State::Text;
            self.section_start = self.index + 1;
        }
    }

    fn state_in_processing_instruction(&mut self, c: char) {
        if c == '>' || self.fast_forward_to('>') {
            let (start, end) = (self.section_start, self.index);
            self.on_processing_instruction(start, end);
            self.state = State::Text;
            self.section_start = self.index + 1;
        }
    }

    fn state_before_comment(&mut self, c: char) {
        if c == '-' {
            self.state = State::InCommentLike;
            self.current_sequence = Some(COMMENT_END);
            // Allow short comments (eg. <!-->).
            self.sequence_index = 2;
            self.section_start = self.index + 1;
        } else {
            self.state = State::InDeclaration;
        }
    }

    fn state_in_special_comment(&mut self, c: char) {
        if c == '>' || self.fast_forward_to('>') {
            let (start, end) = (self.section_start, self.index);
            self.on_comment(start, end);
            self.state = State::Text;
            self.section_start = self.index + 1;
        }
    }

    fn state_before_special_s(&mut self, c: char) {
        let lower = lower_code(c);
        if lower == SCRIPT_END[3] as u32 {
            self.start_special(SCRIPT_END, 4);
        } else if lower == STYLE_END[3] as u32 {
            self.start_special(STYLE_END, 4);
        } else {
            self.state = State::InTagName;
            self.state_in_tag_name(c);
        }
    }

    // ---- Entities ---------------------------------------------------------

    fn state_before_entity(&mut self, c: char) {
        // Start excess with 1 to include the '&'.
        self.entity_excess = 1;
        self.entity_result = 0;
        if c == '#' {
            self.state = State::BeforeNumericEntity;
        } else if c == '&' {
            // We have two `&` characters in a row. Stay in the current state.
        } else {
            self.trie_index = 0;
            self.trie_current = HTML_TREE[0];
            self.state = State::InNamedEntity;
            self.state_in_named_entity(c);
        }
    }

    fn state_in_named_entity(&mut self, c: char) {
        self.entity_excess += 1;
        let branch = determine_branch(HTML_TREE, self.trie_current, self.trie_index + 1, c as u32);
        if branch < 0 {
            self.emit_named_entity();
            self.index -= 1;
            return;
        }
        self.trie_index = branch as usize;
        self.trie_current = HTML_TREE[self.trie_index];
        let masked = self.trie_current & VALUE_LENGTH;
        // If the branch is a value, store it and continue.
        if masked != 0 {
            // The mask is the number of bytes of the value, including the current byte.
            let value_length = ((masked >> 14) - 1) as usize;
            // If we have a legacy entity while parsing strictly, just skip the number of bytes.
            if !self.allow_legacy_entity() && c != ';' {
                self.trie_index += value_length;
            } else {
                // Add 1 as we have already incremented the excess.
                let entity_start = self.index - self.entity_excess as isize + 1;
                if entity_start > self.section_start {
                    let start = self.section_start;
                    self.emit_partial(start, entity_start);
                }
                self.entity_result = self.trie_index as u64;
                self.trie_index += value_length;
                self.entity_excess = 0;
                self.section_start = self.index + 1;
                if value_length == 0 {
                    self.emit_named_entity();
                }
            }
        }
    }

    fn emit_named_entity(&mut self) {
        self.state = self.base_state;
        if self.entity_result == 0 {
            return;
        }
        let idx = self.entity_result as usize;
        let value_length = (HTML_TREE[idx] & VALUE_LENGTH) >> 14;
        match value_length {
            1 => {
                let cp = (HTML_TREE[idx] & !VALUE_LENGTH) as u32;
                self.emit_code_point(cp);
            }
            2 => {
                let cp = HTML_TREE[idx + 1] as u32;
                self.emit_code_point(cp);
            }
            3 => {
                let high = HTML_TREE[idx + 1] as u32;
                let low = HTML_TREE[idx + 2] as u32;
                let cp = 0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00);
                self.emit_code_point(cp);
            }
            _ => {}
        }
    }

    fn state_before_numeric_entity(&mut self, c: char) {
        if lower_code(c) == 'x' as u32 {
            self.entity_excess += 1;
            self.state = State::InHexEntity;
        } else {
            self.state = State::InNumericEntity;
            self.state_in_numeric_entity(c);
        }
    }

    fn emit_numeric_entity(&mut self, strict: bool) {
        let entity_start = self.index - self.entity_excess as isize - 1;
        let number_start = entity_start + 2 + isize::from(self.state == State::InHexEntity);
        if number_start != self.index {
            // Emit leading data if any.
            if entity_start > self.section_start {
                let start = self.section_start;
                self.emit_partial(start, entity_start);
            }
            self.section_start = self.index + isize::from(strict);
            let cp = if self.entity_result > 0x10ffff {
                0xfffd
            } else {
                replace_code_point(self.entity_result as u32)
            };
            self.emit_code_point(cp);
        }
        self.state = self.base_state;
    }

    fn state_in_numeric_entity(&mut self, c: char) {
        if c == ';' {
            self.emit_numeric_entity(true);
        } else if is_number(c) {
            self.entity_result = self
                .entity_result
                .saturating_mul(10)
                .saturating_add((c as u32 - '0' as u32) as u64);
            self.entity_excess += 1;
        } else {
            if self.allow_legacy_entity() {
                self.emit_numeric_entity(false);
            } else {
                self.state = self.base_state;
            }
            self.index -= 1;
        }
    }

    fn state_in_hex_entity(&mut self, c: char) {
        if c == ';' {
            self.emit_numeric_entity(true);
        } else if is_number(c) {
            self.entity_result = self
                .entity_result
                .saturating_mul(16)
                .saturating_add((c as u32 - '0' as u32) as u64);
            self.entity_excess += 1;
        } else if is_hex_letter(c) {
            self.entity_result = self
                .entity_result
                .saturating_mul(16)
                .saturating_add((lower_code(c) - 'a' as u32 + 10) as u64);
            self.entity_excess += 1;
        } else {
            if self.allow_legacy_entity() {
                self.emit_numeric_entity(false);
            } else {
                self.state = self.base_state;
            }
            self.index -= 1;
        }
    }

    fn allow_legacy_entity(&self) -> bool {
        matches!(self.base_state, State::Text | State::InSpecialTag)
    }

    fn emit_partial(&mut self, start: isize, end: isize) {
        if !matches!(self.base_state, State::Text | State::InSpecialTag) {
            self.on_attribdata_range(start, end);
        } else {
            self.on_text_range(start, end);
        }
    }

    fn emit_code_point(&mut self, cp: u32) {
        if !matches!(self.base_state, State::Text | State::InSpecialTag) {
            self.on_attrib_entity(cp);
        } else {
            self.on_text_entity(cp);
        }
    }

    // Comments, declarations, CDATA and processing instructions produce no
    // events the markdown converter or text extractor consume.
    fn on_comment(&mut self, _start: isize, _end: isize) {}
    fn on_cdata(&mut self, _start: isize, _end: isize) {}
    fn on_declaration(&mut self, _start: isize, _end: isize) {}
    fn on_processing_instruction(&mut self, _start: isize, _end: isize) {}

    // ---- Driver -----------------------------------------------------------

    fn cleanup(&mut self) {
        if self.section_start != self.index {
            if self.state == State::Text
                || (self.state == State::InSpecialTag && self.sequence_index == 0)
            {
                let (start, end) = (self.section_start, self.index);
                self.on_text_range(start, end);
                self.section_start = self.index;
            } else if matches!(
                self.state,
                State::InAttributeValueDq | State::InAttributeValueSq | State::InAttributeValueNq
            ) {
                let (start, end) = (self.section_start, self.index);
                self.on_attribdata_range(start, end);
                self.section_start = self.index;
            }
        }
    }

    fn parse(&mut self) {
        while self.index < self.len() {
            let c = self.chars[self.index as usize];
            match self.state {
                State::Text => self.state_text(c),
                State::SpecialStartSequence => self.state_special_start_sequence(c),
                State::InSpecialTag => self.state_in_special_tag(c),
                State::CdataSequence => self.state_cdata_sequence(c),
                State::InAttributeValueDq => self.state_in_attribute_value_double_quotes(c),
                State::InAttributeName => self.state_in_attribute_name(c),
                State::InCommentLike => self.state_in_comment_like(c),
                State::InSpecialComment => self.state_in_special_comment(c),
                State::BeforeAttributeName => self.state_before_attribute_name(c),
                State::InTagName => self.state_in_tag_name(c),
                State::InClosingTagName => self.state_in_closing_tag_name(c),
                State::BeforeTagName => self.state_before_tag_name(c),
                State::AfterAttributeName => self.state_after_attribute_name(c),
                State::InAttributeValueSq => self.state_in_attribute_value_single_quotes(c),
                State::BeforeAttributeValue => self.state_before_attribute_value(c),
                State::BeforeClosingTagName => self.state_before_closing_tag_name(c),
                State::AfterClosingTagName => self.state_after_closing_tag_name(c),
                State::BeforeSpecialS => self.state_before_special_s(c),
                State::InAttributeValueNq => self.state_in_attribute_value_no_quotes(c),
                State::InSelfClosingTag => self.state_in_self_closing_tag(c),
                State::InDeclaration => self.state_in_declaration(c),
                State::BeforeDeclaration => self.state_before_declaration(c),
                State::BeforeComment => self.state_before_comment(c),
                State::InProcessingInstruction => self.state_in_processing_instruction(c),
                State::InNamedEntity => self.state_in_named_entity(c),
                State::BeforeEntity => self.state_before_entity(c),
                State::InHexEntity => self.state_in_hex_entity(c),
                State::InNumericEntity => self.state_in_numeric_entity(c),
                State::BeforeNumericEntity => self.state_before_numeric_entity(c),
            }
            self.index += 1;
        }
        self.cleanup();
    }

    fn finish(&mut self) {
        if self.state == State::InNamedEntity {
            self.emit_named_entity();
        }
        // If there is remaining data, emit it in a reasonable way.
        if self.section_start < self.index {
            self.handle_trailing_data();
        }
        self.on_end();
    }

    fn handle_trailing_data(&mut self) {
        let end_index = self.len();
        if self.state == State::InCommentLike {
            let sequence = self.current_sequence.unwrap_or(&[]);
            let (start, end) = (self.section_start, end_index);
            if sequence == CDATA_END {
                self.on_cdata(start, end);
            } else {
                self.on_comment(start, end);
            }
        } else if self.state == State::InNumericEntity && self.allow_legacy_entity() {
            self.emit_numeric_entity(false);
            // All trailing data will have been consumed.
        } else if self.state == State::InHexEntity && self.allow_legacy_entity() {
            self.emit_numeric_entity(false);
            // All trailing data will have been consumed.
        } else if matches!(
            self.state,
            State::InTagName
                | State::BeforeAttributeName
                | State::BeforeAttributeValue
                | State::AfterAttributeName
                | State::InAttributeName
                | State::InAttributeValueSq
                | State::InAttributeValueDq
                | State::InAttributeValueNq
                | State::InClosingTagName
        ) {
            // If we are currently in an opening or closing tag, not calling the
            // respective callback signals that the tag should be ignored.
        } else {
            let (start, end) = (self.section_start, end_index);
            self.on_text_range(start, end);
        }
    }
}

/// Parse `html` in HTML mode and emit events into `sink`.
pub fn parse_html<S: HtmlSink>(html: &str, sink: &mut S) {
    let chars: Vec<char> = html.chars().collect();
    let mut parser = Parser {
        sink,
        chars,
        state: State::Text,
        section_start: 0,
        index: 0,
        base_state: State::Text,
        is_special: false,
        current_sequence: None,
        sequence_index: 0,
        trie_index: 0,
        trie_current: 0,
        entity_result: 0,
        entity_excess: 0,
        tagname: String::new(),
        attribname: String::new(),
        attribvalue: String::new(),
        attribs: None,
        stack: Vec::new(),
        foreign_context: Vec::new(),
    };
    parser.parse();
    parser.finish();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Events {
        log: Vec<String>,
    }

    impl HtmlSink for Events {
        fn on_open_tag(&mut self, name: &str, attrs: &Attrs) {
            let mut text = format!("<{name}");
            for (key, value) in &attrs.entries {
                text.push_str(&format!(" {key}={value:?}"));
            }
            text.push('>');
            self.log.push(text);
        }

        fn on_text(&mut self, text: &str) {
            self.log.push(format!("text:{text:?}"));
        }

        fn on_close_tag(&mut self, name: &str, implied: bool) {
            self.log.push(format!("</{name}{}>", if implied { " implied" } else { "" }));
        }
    }

    fn events(html: &str) -> Vec<String> {
        let mut sink = Events::default();
        parse_html(html, &mut sink);
        sink.log
    }

    #[test]
    fn parses_tags_attributes_text_and_entities() {
        let log = events("<p class=\"a b\" data-x='1' hidden>Hello &amp; caf&eacute; &#x1F600;</p>");
        assert_eq!(
            log,
            vec![
                "<p class=\"a b\" data-x=\"1\" hidden=\"\">".to_string(),
                "text:\"Hello \"".to_string(),
                "text:\"&\"".to_string(),
                "text:\" caf\"".to_string(),
                "text:\"é\"".to_string(),
                "text:\" \"".to_string(),
                "text:\"😀\"".to_string(),
                "</p>".to_string(),
            ]
        );
    }

    #[test]
    fn closes_implied_elements_and_void_elements() {
        let log = events("<ul><li>one<li>two</ul><p>a<div>b</div>");
        assert_eq!(
            log,
            vec![
                "<ul>".to_string(),
                "<li>".to_string(),
                "text:\"one\"".to_string(),
                "</li implied>".to_string(),
                "<li>".to_string(),
                "text:\"two\"".to_string(),
                "</li implied>".to_string(),
                "</ul>".to_string(),
                "<p>".to_string(),
                "text:\"a\"".to_string(),
                "</p implied>".to_string(),
                "<div>".to_string(),
                "text:\"b\"".to_string(),
                "</div>".to_string(),
            ]
        );
        let log = events("<p>a<br>b</p>");
        assert_eq!(
            log,
            vec![
                "<p>".to_string(),
                "text:\"a\"".to_string(),
                "<br>".to_string(),
                "</br implied>".to_string(),
                "text:\"b\"".to_string(),
                "</p>".to_string(),
            ]
        );
    }

    #[test]
    fn raw_text_elements_do_not_parse_markup() {
        let log = events("<p>x<script>if (a < b) { \"<b>\" }</script>y</p>");
        assert_eq!(
            log,
            vec![
                "<p>".to_string(),
                "text:\"x\"".to_string(),
                "<script>".to_string(),
                "text:\"if (a < b) { \\\"<b>\\\" }\"".to_string(),
                "</script>".to_string(),
                "text:\"y\"".to_string(),
                "</p>".to_string(),
            ]
        );
        let log = events("<title>a &amp; b</title>");
        assert_eq!(
            log,
            vec![
                "<title>".to_string(),
                "text:\"a \"".to_string(),
                "text:\"&\"".to_string(),
                "text:\" b\"".to_string(),
                "</title>".to_string(),
            ]
        );
    }

    #[test]
    fn ignores_comments_and_doctype() {
        let log = events("<!doctype html><!-- secret --><p>ok</p>");
        assert_eq!(log, vec!["<p>".to_string(), "text:\"ok\"".to_string(), "</p>".to_string()]);
    }

    #[test]
    fn mismatched_end_tags_close_open_elements() {
        let log = events("<main><p>visible</main></p></unknown>");
        assert_eq!(
            log,
            vec![
                "<main>".to_string(),
                "<p>".to_string(),
                "text:\"visible\"".to_string(),
                "</p implied>".to_string(),
                "</main>".to_string(),
                "<p>".to_string(),
                "</p>".to_string(),
            ]
        );
    }
}
