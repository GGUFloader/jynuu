//! The deck spec and the `.pptx` writer.
//!
//! Two halves, and the split is the point. `parse` is the forgiving half: a
//! model's outline becomes a deck that can be drawn - an unknown layout becomes
//! bullets, a list longer than a slide holds is split into continuation slides,
//! a slide with nothing on it is dropped rather than drawn as an empty frame.
//! `write` is the strict half: it emits OOXML and then validates the package
//! the way a viewer does, because a deck that opens with a repair prompt reads
//! as a broken feature rather than an error message.
//!
//! Every slide is drawn as explicit shapes on one blank layout. A layout per
//! deck type would mean a layout part per type and a placeholder index to keep
//! in sync; drawing the boxes is smaller, and a box cannot disagree with a
//! placeholder.

use crate::ooxml::{
    escape, rel, write_checked, Package, CT_APP, CT_CORE, CT_NOTES_MASTER, CT_NOTES_SLIDE,
    CT_PRESENTATION, CT_PRES_PROPS, CT_SLIDE, CT_SLIDE_LAYOUT, CT_SLIDE_MASTER, CT_TABLE_STYLES,
    CT_THEME, CT_VIEW_PROPS,
};
use crate::props;
use serde_json::Value;
use std::path::Path;

//: The slide is 16:9, at 914400 EMU to the inch.
const SLIDE_W: i64 = 12_192_000;
const SLIDE_H: i64 = 6_858_000;

/// How much fits on one slide before it becomes two.
const MAX_BULLETS: usize = 7;
const MAX_COLUMNS: usize = 3;
const MAX_COLUMN_BULLETS: usize = 6;
const MAX_METRICS: usize = 4;
const MAX_STEPS: usize = 5;
const MAX_SLIDES: usize = 60;
const MAX_LINE_CHARS: usize = 320;
const MAX_NOTES_CHARS: usize = 2000;
const MAX_KICKER_CHARS: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Title,
    Section,
    Bullets,
    Columns,
    Quote,
    Stats,
    Steps,
    Closing,
    /// A title and one picture.
    Image,
}

impl Layout {
    fn parse(text: &str) -> Layout {
        match text {
            "title" => Layout::Title,
            "section" => Layout::Section,
            "columns" | "two_column" | "three_columns" | "column" => Layout::Columns,
            "quote" => Layout::Quote,
            "stats" | "stat" => Layout::Stats,
            "steps" | "procedure" => Layout::Steps,
            "closing" => Layout::Closing,
            "image" | "picture" | "photo" | "figure" => Layout::Image,
            _ => Layout::Bullets,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Layout::Title => "title",
            Layout::Section => "section",
            Layout::Bullets => "bullets",
            Layout::Columns => "columns",
            Layout::Quote => "quote",
            Layout::Stats => "stats",
            Layout::Steps => "steps",
            Layout::Closing => "closing",
            Layout::Image => "image",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Bullet {
    pub text: String,
    pub level: u8,
}

#[derive(Debug, Clone)]
pub struct Column {
    pub heading: String,
    pub bullets: Vec<Bullet>,
}

#[derive(Debug, Clone)]
pub struct Metric {
    pub value: String,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct Step {
    pub title: String,
    pub detail: String,
}

#[derive(Debug, Clone, Default)]
pub struct Slide {
    pub layout: Option<Layout>,
    pub title: String,
    pub subtitle: String,
    pub kicker: String,
    pub bullets: Vec<Bullet>,
    pub columns: Vec<Column>,
    pub metrics: Vec<Metric>,
    pub steps: Vec<Step>,
    pub quote: String,
    pub attribution: String,
    pub notes: String,
    /// For the image layout: the file, and the alt text beside it.
    pub image: String,
    pub image_alt: String,
}

impl Slide {
    fn layout(&self) -> Layout {
        self.layout.unwrap_or(Layout::Bullets)
    }
}

/// A colour set: the surface, the two inks, and the accent.
#[derive(Debug, Clone)]
pub struct Palette {
    pub background: String,
    pub title: String,
    pub body: String,
    pub accent: String,
    pub muted: String,
}

fn named_colour(name: &str) -> Option<&'static str> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "navy" | "ink" => "1F2933",
        "slate" => "334E68",
        "teal" => "0E7C7B",
        "amber" | "gold" => "B7791F",
        "plum" => "6B3F69",
        "sand" => "F3EFE7",
        "ivory" | "paper" | "white" => "FFFFFF",
        "red" | "crimson" => "B4232C",
        "green" => "2F6B4F",
        "grey" | "gray" | "muted" => "7B8794",
        _ => return None,
    })
}

/// `#RRGGBB`, `RRGGBB` or a colour word. Returns `None` for anything else, so
/// a caller can report what it could not read instead of drawing black.
pub fn parse_colour(value: &str) -> Option<String> {
    let text = value.trim().trim_start_matches('#');
    if text.len() == 6 && text.chars().all(|ch| ch.is_ascii_hexdigit()) {
        return Some(text.to_ascii_uppercase());
    }
    named_colour(text).map(str::to_string)
}

pub fn palette_for(theme: &str) -> Palette {
    match theme.trim().to_ascii_lowercase().as_str() {
        "sand" => Palette {
            background: "F7F3EA".into(),
            title: "2B2A26".into(),
            body: "4A463E".into(),
            accent: "A9743B".into(),
            muted: "857F72".into(),
        },
        "plum" => Palette {
            background: "2A1E2E".into(),
            title: "F6EFF7".into(),
            body: "D6C9DA".into(),
            accent: "D69BB5".into(),
            muted: "A18FA6".into(),
        },
        "ink" => Palette {
            background: "101820".into(),
            title: "F2F4F7".into(),
            body: "C3CBD5".into(),
            accent: "5AA9C9".into(),
            muted: "8A97A6".into(),
        },
        _ => Palette {
            background: "FFFFFF".into(),
            title: "1F2933".into(),
            body: "3E4C59".into(),
            accent: "0E7C7B".into(),
            muted: "7B8794".into(),
        },
    }
}

/// A deck ready to draw.
#[derive(Debug, Clone)]
pub struct Deck {
    pub title: String,
    pub subtitle: String,
    pub theme: String,
    pub palette: Palette,
    pub slides: Vec<Slide>,
    pub title_slide_added: bool,
    pub clipped: Vec<String>,
    pub design_notes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Written {
    pub slides: usize,
    pub bytes: u64,
    pub outline: Vec<String>,
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

fn text_of(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::Bool(true) => "Yes".to_string(),
        Value::Bool(false) => "No".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.trim().to_string(),
        other => other.to_string(),
    }
}

fn clip(value: &Value, limit: usize, clipped: &mut Vec<String>) -> String {
    let text = text_of(value).split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= limit {
        return text;
    }
    let cut: String = text.chars().take(limit).collect();
    let cut = match cut.rfind(' ') {
        Some(at) => cut[..at].to_string(),
        None => cut,
    };
    clipped.push(format!("{}…", text.chars().take(80).collect::<String>()));
    format!("{}…", cut.trim_end())
}

fn strip_marker(line: &str) -> &str {
    let trimmed = line.trim_start();
    for marker in ["- ", "* ", "• ", "– ", "— "] {
        if let Some(rest) = trimmed.strip_prefix(marker) {
            return rest.trim_start();
        }
    }
    trimmed
}

fn bullets_from(value: &Value, clipped: &mut Vec<String>) -> Vec<Bullet> {
    let mut out = Vec::new();
    let items: Vec<Value> = match value {
        Value::String(text) => text
            .lines()
            .map(|line| Value::String(line.to_string()))
            .collect(),
        Value::Array(items) => items.clone(),
        Value::Null => Vec::new(),
        other => vec![other.clone()],
    };
    for item in items {
        let (text, level) = match &item {
            Value::Object(map) => {
                let raw = map
                    .get("text")
                    .or_else(|| map.get("bullet"))
                    .or_else(|| map.get("line"))
                    .cloned()
                    .unwrap_or(Value::Null);
                let level = map
                    .get("level")
                    .or_else(|| map.get("indent"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u8;
                (clip(&raw, MAX_LINE_CHARS, clipped), level.min(2))
            }
            Value::String(line) => {
                let indent = line.len() - line.trim_start().len();
                let level = if indent >= 2 { 1 } else { 0 };
                (
                    clip(&Value::String(strip_marker(line).to_string()), MAX_LINE_CHARS, clipped),
                    level,
                )
            }
            other => (clip(other, MAX_LINE_CHARS, clipped), 0),
        };
        if !text.is_empty() {
            out.push(Bullet { text, level });
        }
    }
    out
}

fn columns_from(value: &Value, clipped: &mut Vec<String>) -> Vec<Column> {
    let Value::Array(items) = value else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items.iter().take(MAX_COLUMNS) {
        match item {
            Value::Object(map) => {
                let heading = clip(
                    map.get("heading").or_else(|| map.get("title")).unwrap_or(&Value::Null),
                    MAX_LINE_CHARS,
                    clipped,
                );
                let bullets: Vec<Bullet> = bullets_from(
                    map.get("bullets").or_else(|| map.get("items")).unwrap_or(&Value::Null),
                    clipped,
                )
                .into_iter()
                .take(26)
                .collect();
                if !heading.is_empty() || !bullets.is_empty() {
                    out.push(Column { heading, bullets });
                }
            }
            other => {
                let heading = clip(other, MAX_LINE_CHARS, clipped);
                if !heading.is_empty() {
                    out.push(Column { heading, bullets: Vec::new() });
                }
            }
        }
    }
    out
}

fn metrics_from(value: &Value, clipped: &mut Vec<String>) -> Vec<Metric> {
    let items: Vec<Value> = match value {
        Value::String(text) => text
            .lines()
            .map(|line| Value::String(line.to_string()))
            .collect(),
        Value::Array(items) => items.clone(),
        Value::Null => Vec::new(),
        other => vec![other.clone()],
    };
    let mut out = Vec::new();
    for item in items.into_iter().take(12) {
        let (value, label) = match &item {
            Value::Object(map) => (
                map.get("value")
                    .or_else(|| map.get("number"))
                    .or_else(|| map.get("metric"))
                    .cloned()
                    .unwrap_or(Value::Null),
                map.get("label")
                    .or_else(|| map.get("caption"))
                    .or_else(|| map.get("note"))
                    .cloned()
                    .unwrap_or(Value::Null),
            ),
            other => {
                let text = text_of(other);
                match text.split_once('|') {
                    Some((value, label)) => {
                        (Value::String(value.to_string()), Value::String(label.to_string()))
                    }
                    None => (Value::String(text), Value::Null),
                }
            }
        };
        let value = clip(&value, MAX_LINE_CHARS, clipped);
        let label = clip(&label, MAX_LINE_CHARS, clipped);
        if !value.is_empty() || !label.is_empty() {
            out.push(Metric { value, label });
        }
    }
    out
}

fn steps_from(value: &Value, clipped: &mut Vec<String>) -> Vec<Step> {
    let items: Vec<Value> = match value {
        Value::String(text) => text
            .lines()
            .map(|line| Value::String(line.to_string()))
            .collect(),
        Value::Array(items) => items.clone(),
        Value::Null => Vec::new(),
        other => vec![other.clone()],
    };
    let mut out = Vec::new();
    for item in items.into_iter().take(15) {
        let (title, detail) = match &item {
            Value::Object(map) => (
                map.get("title")
                    .or_else(|| map.get("step"))
                    .or_else(|| map.get("name"))
                    .cloned()
                    .unwrap_or(Value::Null),
                map.get("detail")
                    .or_else(|| map.get("description"))
                    .or_else(|| map.get("text"))
                    .cloned()
                    .unwrap_or(Value::Null),
            ),
            other => {
                let text = text_of(other);
                match text.split_once(':') {
                    Some((title, detail)) => (
                        Value::String(strip_marker(title).to_string()),
                        Value::String(detail.to_string()),
                    ),
                    None => (Value::String(strip_marker(&text).to_string()), Value::Null),
                }
            }
        };
        let title = clip(&title, MAX_LINE_CHARS, clipped);
        let detail = clip(&detail, MAX_LINE_CHARS, clipped);
        if !title.is_empty() || !detail.is_empty() {
            out.push(Step { title, detail });
        }
    }
    out
}

fn slide_from(raw: &Value, clipped: &mut Vec<String>) -> Option<Slide> {
    let owned;
    let raw = match raw {
        Value::String(title) => {
            let mut map = serde_json::Map::new();
            map.insert("title".into(), Value::String(title.clone()));
            owned = Value::Object(map);
            &owned
        }
        Value::Object(_) => raw,
        _ => return None,
    };
    let map = raw.as_object()?;
    let mut layout = Layout::parse(
        &text_of(map.get("layout").or_else(|| map.get("type")).unwrap_or(&Value::Null))
            .to_lowercase()
            .replace(' ', "_"),
    );
    let metrics = metrics_from(map.get("metrics").or_else(|| map.get("stats")).unwrap_or(&Value::Null), clipped);
    let steps = steps_from(map.get("steps").or_else(|| map.get("procedure")).unwrap_or(&Value::Null), clipped);
    let columns = columns_from(map.get("columns").unwrap_or(&Value::Null), clipped);
    let quote = clip(map.get("quote").or_else(|| map.get("text")).unwrap_or(&Value::Null), MAX_LINE_CHARS, clipped);
    // A layout that needs something the outline did not give it falls back to
    // one that can be drawn from what is there, rather than drawing an empty
    // frame a presenter has to skip past live.
    if layout == Layout::Stats && metrics.is_empty() {
        layout = Layout::Bullets;
    }
    if layout == Layout::Steps && steps.is_empty() {
        layout = Layout::Bullets;
    }
    if layout == Layout::Columns && columns.is_empty() {
        layout = Layout::Bullets;
    }
    if layout == Layout::Quote && quote.is_empty() {
        layout = Layout::Bullets;
    }
    let mut slide = Slide {
        layout: Some(layout),
        title: clip(map.get("title").or_else(|| map.get("heading")).unwrap_or(&Value::Null), MAX_LINE_CHARS, clipped),
        subtitle: clip(
            map.get("subtitle").or_else(|| map.get("subheading")).unwrap_or(&Value::Null),
            MAX_LINE_CHARS,
            clipped,
        ),
        kicker: clip(
            map.get("kicker")
                .or_else(|| map.get("eyebrow"))
                .or_else(|| map.get("role"))
                .unwrap_or(&Value::Null),
            MAX_KICKER_CHARS,
            clipped,
        )
        .to_uppercase(),
        bullets: bullets_from(
            map.get("bullets").or_else(|| map.get("body")).or_else(|| map.get("items")).unwrap_or(&Value::Null),
            clipped,
        ),
        columns,
        metrics,
        steps,
        quote,
        attribution: clip(
            map.get("attribution").or_else(|| map.get("source")).unwrap_or(&Value::Null),
            MAX_LINE_CHARS,
            clipped,
        ),
        notes: clip(
            map.get("notes").or_else(|| map.get("speaker_notes")).unwrap_or(&Value::Null),
            MAX_NOTES_CHARS,
            clipped,
        ),
        image: text_of(
            map.get("image")
                .or_else(|| map.get("picture"))
                .or_else(|| map.get("src"))
                .unwrap_or(&Value::Null),
        ),
        image_alt: clip(
            map.get("alt")
                .or_else(|| map.get("image_alt"))
                .or_else(|| map.get("caption"))
                .unwrap_or(&Value::Null),
            MAX_LINE_CHARS,
            clipped,
        ),
    };
    if slide.title.is_empty()
        && slide.subtitle.is_empty()
        && slide.bullets.is_empty()
        && slide.columns.is_empty()
        && slide.metrics.is_empty()
        && slide.steps.is_empty()
        && slide.quote.is_empty()
        && slide.image.is_empty()
    {
        return None;
    }
    // A picture needs a box to be drawn in, so its own layout is used even when
    // the title is the only text on the slide.
    if layout == Layout::Image && slide.image.is_empty() {
        slide.layout = Some(Layout::Bullets);
    }
    if slide.layout.is_none() {
        slide.layout = Some(Layout::Bullets);
    }
    Some(slide)
}

/// Split a slide that does not fit into ones that do. The continuation carries
/// the same title, so the deck still reads as one section.
fn split_for_layout(slide: Slide) -> Vec<Slide> {
    if slide.layout() == Layout::Bullets && slide.bullets.len() > MAX_BULLETS {
        let chunks: Vec<Vec<Bullet>> = slide.bullets.chunks(MAX_BULLETS).map(|c| c.to_vec()).collect();
        return chunks
            .into_iter()
            .enumerate()
            .map(|(index, chunk)| Slide {
                layout: Some(Layout::Bullets),
                title: if index == 0 {
                    slide.title.clone()
                } else if slide.title.is_empty() {
                    String::new()
                } else {
                    format!("{} (cont.)", slide.title)
                },
                subtitle: if index == 0 { slide.subtitle.clone() } else { String::new() },
                kicker: slide.kicker.clone(),
                bullets: chunk,
                notes: if index == 0 { slide.notes.clone() } else { String::new() },
                ..Slide::default()
            })
            .collect();
    }
    if slide.layout() == Layout::Columns
        && slide.columns.iter().any(|column| column.bullets.len() > MAX_COLUMN_BULLETS)
    {
        let rounds = slide
            .columns
            .iter()
            .map(|column| (column.bullets.len() + MAX_COLUMN_BULLETS - 1) / MAX_COLUMN_BULLETS)
            .max()
            .unwrap_or(1);
        return (0..rounds)
            .map(|round| Slide {
                layout: Some(Layout::Columns),
                title: if round == 0 {
                    slide.title.clone()
                } else if slide.title.is_empty() {
                    String::new()
                } else {
                    format!("{} (cont.)", slide.title)
                },
                subtitle: if round == 0 { slide.subtitle.clone() } else { String::new() },
                kicker: slide.kicker.clone(),
                columns: slide
                    .columns
                    .iter()
                    .map(|column| Column {
                        heading: column.heading.clone(),
                        bullets: column
                            .bullets
                            .iter()
                            .skip(round * MAX_COLUMN_BULLETS)
                            .take(MAX_COLUMN_BULLETS)
                            .cloned()
                            .collect(),
                    })
                    .collect(),
                notes: if round == 0 { slide.notes.clone() } else { String::new() },
                ..Slide::default()
            })
            .collect();
    }
    // A stats slide with six figures, or a nine-step procedure, stops being a
    // row and needs a second slide.
    let (items, limit) = match slide.layout() {
        Layout::Stats => (slide.metrics.len(), MAX_METRICS),
        Layout::Steps => (slide.steps.len(), MAX_STEPS),
        _ => (0, usize::MAX),
    };
    if items > limit {
        let rounds = (items + limit - 1) / limit;
        let mut out = Vec::new();
        for round in 0..rounds {
            let mut part = slide.clone();
            part.title = if round == 0 {
                slide.title.clone()
            } else if slide.title.is_empty() {
                String::new()
            } else {
                format!("{} (cont.)", slide.title)
            };
            part.subtitle = if round == 0 { slide.subtitle.clone() } else { String::new() };
            part.notes = if round == 0 { slide.notes.clone() } else { String::new() };
            if slide.layout() == Layout::Stats {
                part.metrics = slide
                    .metrics
                    .iter()
                    .skip(round * limit)
                    .take(limit)
                    .cloned()
                    .collect();
            } else {
                part.steps = slide
                    .steps
                    .iter()
                    .skip(round * limit)
                    .take(limit)
                    .cloned()
                    .collect();
            }
            out.push(part);
        }
        return out;
    }
    vec![slide]
}

/// One slide spec, read the way a deck's slide is read. `revise_presentation`
/// uses this so a slide it adds or replaces goes through the same forgiving
/// half as a deck a model wrote, clipping and all.
pub fn slide_spec(raw: &Value) -> Result<Slide, String> {
    let mut clipped = Vec::new();
    slide_from(raw, &mut clipped).ok_or_else(|| "that slide has nothing on it".to_string())
}

pub fn parse(raw: &Value) -> Result<Deck, String> {
    let map = raw
        .as_object()
        .ok_or_else(|| "the deck must be an object with a title and a slides list".to_string())?;
    let slides_raw = map
        .get("slides")
        .or_else(|| map.get("deck"))
        .ok_or_else(|| "a deck needs a slides list".to_string())?;
    let slides_value = slides_raw
        .as_array()
        .ok_or_else(|| "slides must be a list of slide objects".to_string())?;
    if slides_value.is_empty() {
        return Err("the deck has no slides".to_string());
    }
    let mut clipped = Vec::new();
    let mut slides = Vec::new();
    for item in slides_value.iter().take(MAX_SLIDES) {
        if let Some(slide) = slide_from(item, &mut clipped) {
            slides.extend(split_for_layout(slide));
        }
    }
    if slides.is_empty() {
        return Err("every slide was empty - a deck needs at least one line of text".to_string());
    }

    let mut title = clip(map.get("title").or_else(|| map.get("name")).unwrap_or(&Value::Null), MAX_LINE_CHARS, &mut clipped);
    let subtitle = clip(
        map.get("subtitle").or_else(|| map.get("description")).unwrap_or(&Value::Null),
        MAX_LINE_CHARS,
        &mut clipped,
    );
    if title.is_empty() && subtitle.is_empty() {
        title = "Presentation".to_string();
    }
    // A deck that does not open with a cover gets one: a deck read cold needs
    // to say what it is.
    let mut added = false;
    if slides[0].layout() != Layout::Title && (!title.is_empty() || !subtitle.is_empty()) {
        slides.insert(
            0,
            Slide {
                layout: Some(Layout::Title),
                title: title.clone(),
                subtitle: subtitle.clone(),
                ..Slide::default()
            },
        );
        added = true;
    }

    let theme = text_of(map.get("theme").unwrap_or(&Value::Null));
    let mut palette = palette_for(&theme);
    let mut design_notes = Vec::new();
    if let Some(design) = map.get("design").or_else(|| map.get("style")).and_then(Value::as_object) {
        for key in ["background", "title", "title_color", "body", "body_color", "accent", "muted"] {
            let Some(value) = design.get(key).and_then(Value::as_str) else {
                continue;
            };
            let Some(colour) = parse_colour(value) else {
                design_notes.push(format!("`{key}` was \"{value}\", which is not a colour"));
                continue;
            };
            match key {
                "background" => palette.background = colour,
                "title" | "title_color" => palette.title = colour,
                "body" | "body_color" => palette.body = colour,
                "accent" => palette.accent = colour,
                _ => palette.muted = colour,
            }
        }
    }

    Ok(Deck {
        title,
        subtitle,
        theme,
        palette,
        slides,
        title_slide_added: added,
        clipped,
        design_notes,
    })
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

struct Run {
    text: String,
    size: u32, // hundredths of a point
    bold: bool,
    italic: bool,
    colour: String,
}

struct Para {
    runs: Vec<Run>,
    bullet: bool,
    level: u8,
    align: &'static str,
    space_before: u32,
}

impl Default for Para {
    fn default() -> Self {
        Self {
            runs: Vec::new(),
            bullet: false,
            level: 0,
            align: "l",
            space_before: 0,
        }
    }
}

fn runs_from(text: &str, palette: &Palette, size: u32, colour: &str, bold: bool) -> Vec<Run> {
    let mut runs = Vec::new();
    let mut bold_open = false;
    let mut buffer = String::new();
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '*' && chars.peek() == Some(&'*') {
            chars.next();
            if !buffer.is_empty() {
                runs.push(Run {
                    text: std::mem::take(&mut buffer),
                    size,
                    bold: bold || bold_open,
                    italic: false,
                    colour: colour.to_string(),
                });
            }
            bold_open = !bold_open;
            continue;
        }
        buffer.push(ch);
    }
    if !buffer.is_empty() {
        runs.push(Run {
            text: buffer,
            size,
            bold: bold || bold_open,
            italic: false,
            colour: colour.to_string(),
        });
    }
    let _ = palette;
    runs
}

fn para(text: &str, size: u32, colour: &str, palette: &Palette, bold: bool) -> Para {
    Para {
        runs: runs_from(text, palette, size, colour, bold),
        ..Para::default()
    }
}

fn paragraphs_xml(paras: &[Para]) -> String {
    let mut xml = String::new();
    for para in paras {
        xml.push_str("<a:p>");
        xml.push_str(&format!(
            "<a:pPr algn=\"{}\" marL=\"{}\" indent=\"{}\">",
            para.align,
            if para.bullet { 260_000 + para.level as i64 * 260_000 } else { 0 },
            if para.bullet { -260_000 } else { 0 }
        ));
        if para.space_before > 0 {
            xml.push_str(&format!(
                "<a:spcBef><a:spcPts val=\"{}\"/></a:spcBef>",
                para.space_before
            ));
        }
        if para.bullet {
            xml.push_str(
                "<a:buFont typeface=\"Arial\"/><a:buChar char=\"\u{2022}\"/>",
            );
        } else {
            xml.push_str("<a:buNone/>");
        }
        xml.push_str("</a:pPr>");
        if para.runs.is_empty() {
            xml.push_str("<a:endParaRPr lang=\"en-US\"/>");
        }
        for run in &para.runs {
            xml.push_str("<a:r>");
            xml.push_str(&format!(
                "<a:rPr lang=\"en-US\" sz=\"{}\"{}{} dirty=\"0\"><a:solidFill><a:srgbClr val=\"{}\"/></a:solidFill></a:rPr>",
                run.size,
                if run.bold { " b=\"1\"" } else { "" },
                if run.italic { " i=\"1\"" } else { "" },
                run.colour
            ));
            xml.push_str(&format!("<a:t>{}</a:t>", escape(&run.text)));
            xml.push_str("</a:r>");
        }
        xml.push_str("</a:p>");
    }
    xml
}

struct Shape {
    id: usize,
    name: String,
    x: i64,
    y: i64,
    cx: i64,
    cy: i64,
    fill: Option<String>,
    paras: Vec<Para>,
    anchor: &'static str,
}

fn shape_xml(shape: &Shape) -> String {
    let mut xml = String::from("<p:sp>");
    xml.push_str(&format!(
        "<p:nvSpPr><p:cNvPr id=\"{}\" name=\"{}\"/><p:cNvSpPr txBox=\"1\"/><p:nvPr/></p:nvSpPr>",
        shape.id,
        escape(&shape.name)
    ));
    xml.push_str(&format!(
        "<p:spPr><a:xfrm><a:off x=\"{}\" y=\"{}\"/><a:ext cx=\"{}\" cy=\"{}\"/></a:xfrm>\
         <a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom>",
        shape.x, shape.y, shape.cx, shape.cy
    ));
    if let Some(fill) = &shape.fill {
        xml.push_str(&format!(
            "<a:solidFill><a:srgbClr val=\"{fill}\"/></a:solidFill><a:ln><a:noFill/></a:ln>"
        ));
    } else {
        xml.push_str("<a:noFill/><a:ln><a:noFill/></a:ln>");
    }
    xml.push_str("</p:spPr>");
    if !shape.paras.is_empty() {
        xml.push_str(&format!(
            "<p:txBody><a:bodyPr wrap=\"square\" anchor=\"{}\"><a:normAutofit/></a:bodyPr><a:lstStyle/>{}</p:txBody>",
            shape.anchor,
            paragraphs_xml(&shape.paras)
        ));
    }
    xml.push_str("</p:sp>");
    xml
}

fn inches(value: f64) -> i64 {
    (value * 914_400.0) as i64
}

fn push_shape(
    shapes: &mut Vec<Shape>,
    id: usize,
    name: &str,
    x: i64,
    y: i64,
    cx: i64,
    cy: i64,
    fill: Option<String>,
    paras: Vec<Para>,
) {
    shapes.push(Shape {
        id,
        name: name.to_string(),
        x,
        y,
        cx,
        cy,
        fill,
        paras,
        anchor: "t",
    });
}

fn slide_shapes(deck: &Deck, slide: &Slide) -> Vec<Shape> {
    let palette = &deck.palette;
    let margin = inches(0.85);
    let content_w = SLIDE_W - margin * 2;
    let mut shapes: Vec<Shape> = Vec::new();
    let mut next_id = 2usize;

    fn text_shape(
        shapes: &mut Vec<Shape>,
        next_id: &mut usize,
        name: &str,
        x: i64,
        y: i64,
        cx: i64,
        cy: i64,
        paras: Vec<Para>,
    ) {
        push_shape(shapes, *next_id, name, x, y, cx, cy, None, paras);
        *next_id += 1;
    }

    let kicker = |value: &str| -> Vec<Para> {
        if value.is_empty() {
            Vec::new()
        } else {
            vec![para(value, 1100, &palette.accent, palette, true)]
        }
    };
    let bar = |y: i64, cx: i64, cy: i64| Shape {
        id: 1,
        name: "Accent".into(),
        x: margin,
        y,
        cx,
        cy,
        fill: Some(palette.accent.clone()),
        paras: Vec::new(),
        anchor: "t",
    };

    match slide.layout() {
        Layout::Title => {
            if !slide.kicker.is_empty() {
                text_shape(&mut shapes, &mut next_id, "Kicker", margin, inches(2.0), content_w, inches(0.4), kicker(&slide.kicker));
            }
            text_shape(
                &mut shapes,
                &mut next_id,
                "Title",
                margin,
                inches(2.5),
                content_w,
                inches(1.9),
                vec![para(&slide.title, 4400, &palette.title, palette, true)],
            );
            if !slide.subtitle.is_empty() {
                text_shape(
                    &mut shapes,
                    &mut next_id,
                    "Subtitle",
                    margin,
                    inches(4.5),
                    content_w,
                    inches(0.8),
                    vec![para(&slide.subtitle, 2000, &palette.muted, palette, false)],
                );
            }
            shapes.push(bar(inches(4.35), inches(1.4), inches(0.06)));
        }
        Layout::Section | Layout::Closing => {
            shapes.push(bar(inches(2.6), inches(0.09), inches(1.7)));
            if !slide.kicker.is_empty() {
                text_shape(&mut shapes, &mut next_id, "Kicker", margin + inches(0.4), inches(2.5), content_w, inches(0.4), kicker(&slide.kicker));
            }
            text_shape(
                &mut shapes,
                &mut next_id,
                "Title",
                margin + inches(0.4),
                inches(2.9),
                content_w - inches(0.4),
                inches(1.6),
                vec![para(&slide.title, 3200, &palette.title, palette, true)],
            );
            if !slide.subtitle.is_empty() {
                text_shape(
                    &mut shapes,
                    &mut next_id,
                    "Subtitle",
                    margin + inches(0.4),
                    inches(4.6),
                    content_w - inches(0.4),
                    inches(0.8),
                    vec![para(&slide.subtitle, 1700, &palette.muted, palette, false)],
                );
            }
        }
        Layout::Quote => {
            text_shape(
                &mut shapes,
                &mut next_id,
                "Quote",
                margin,
                inches(2.1),
                content_w,
                inches(2.6),
                vec![para(&format!("\u{201c}{}\u{201d}", slide.quote), 3000, &palette.title, palette, false)],
            );
            if !slide.attribution.is_empty() {
                text_shape(
                    &mut shapes,
                    &mut next_id,
                    "Attribution",
                    margin,
                    inches(4.9),
                    content_w,
                    inches(0.6),
                    vec![para(&format!("\u{2014} {}", slide.attribution), 1500, &palette.muted, palette, false)],
                );
            }
        }
        Layout::Stats => {
            if !slide.kicker.is_empty() {
                text_shape(&mut shapes, &mut next_id, "Kicker", margin, inches(0.5), content_w, inches(0.35), kicker(&slide.kicker));
            }
            text_shape(
                &mut shapes,
                &mut next_id,
                "Title",
                margin,
                inches(0.95),
                content_w,
                inches(1.1),
                vec![para(&slide.title, 2800, &palette.title, palette, true)],
            );
            let count = slide.metrics.len().max(1) as i64;
            let gap = inches(0.3);
            let cell = (content_w - gap * (count - 1)) / count;
            for (index, metric) in slide.metrics.iter().enumerate() {
                text_shape(
                    &mut shapes,
                    &mut next_id,
                    &format!("Metric {}", index + 1),
                    margin + (cell + gap) * index as i64,
                    inches(2.6),
                    cell,
                    inches(2.2),
                    vec![
                        para(&metric.value, 4000, &palette.accent, palette, true),
                        para(&metric.label, 1300, &palette.body, palette, false),
                    ],
                );
            }
        }
        Layout::Steps => {
            if !slide.kicker.is_empty() {
                text_shape(&mut shapes, &mut next_id, "Kicker", margin, inches(0.5), content_w, inches(0.35), kicker(&slide.kicker));
            }
            text_shape(
                &mut shapes,
                &mut next_id,
                "Title",
                margin,
                inches(0.95),
                content_w,
                inches(1.1),
                vec![para(&slide.title, 2800, &palette.title, palette, true)],
            );
            let count = slide.steps.len().max(1) as i64;
            let gap = inches(0.25);
            let cell = (content_w - gap * (count - 1)) / count;
            for (index, step) in slide.steps.iter().enumerate() {
                push_shape(
                    &mut shapes,
                    100 + index,
                    &format!("Card {}", index + 1),
                    margin + (cell + gap) * index as i64,
                    inches(2.45),
                    cell,
                    inches(3.0),
                    Some(palette.background.clone()),
                    Vec::new(),
                );
                text_shape(
                    &mut shapes,
                    &mut next_id,
                    &format!("Step {}", index + 1),
                    margin + (cell + gap) * index as i64 + inches(0.15),
                    inches(2.6),
                    cell - inches(0.3),
                    inches(2.7),
                    vec![
                        para(&format!("{}  {}", index + 1, step.title), 1700, &palette.title, palette, true),
                        para(&step.detail, 1200, &palette.body, palette, false),
                    ],
                );
            }
        }
        Layout::Columns => {
            if !slide.kicker.is_empty() {
                text_shape(&mut shapes, &mut next_id, "Kicker", margin, inches(0.5), content_w, inches(0.35), kicker(&slide.kicker));
            }
            text_shape(
                &mut shapes,
                &mut next_id,
                "Title",
                margin,
                inches(0.9),
                content_w,
                inches(1.1),
                vec![para(&slide.title, 2800, &palette.title, palette, true)],
            );
            let count = slide.columns.len().max(1) as i64;
            let gap = inches(0.35);
            let cell = (content_w - gap * (count - 1)) / count;
            for (index, column) in slide.columns.iter().enumerate() {
                let mut paras = vec![para(&column.heading, 1600, &palette.accent, palette, true)];
                for bullet in &column.bullets {
                    let mut p = para(&bullet.text, 1300, &palette.body, palette, false);
                    p.bullet = true;
                    p.space_before = 600;
                    paras.push(p);
                }
                text_shape(
                    &mut shapes,
                    &mut next_id,
                    &format!("Column {}", index + 1),
                    margin + (cell + gap) * index as i64,
                    inches(2.2),
                    cell,
                    inches(4.4),
                    paras,
                );
            }
        }
        Layout::Image => {
            if !slide.kicker.is_empty() {
                text_shape(&mut shapes, &mut next_id, "Kicker", margin, inches(0.5), content_w, inches(0.35), kicker(&slide.kicker));
            }
            text_shape(
                &mut shapes,
                &mut next_id,
                "Title",
                margin,
                inches(0.9),
                content_w,
                inches(1.0),
                vec![para(&slide.title, 2800, &palette.title, palette, true)],
            );
        }
        Layout::Bullets => {
            if !slide.kicker.is_empty() {
                text_shape(&mut shapes, &mut next_id, "Kicker", margin, inches(0.5), content_w, inches(0.35), kicker(&slide.kicker));
            }
            text_shape(
                &mut shapes,
                &mut next_id,
                "Title",
                margin,
                inches(0.9),
                content_w,
                inches(1.1),
                vec![para(&slide.title, 2800, &palette.title, palette, true)],
            );
            let mut paras = Vec::new();
            for bullet in &slide.bullets {
                let mut p = para(&bullet.text, 1600, &palette.body, palette, false);
                p.bullet = true;
                p.level = bullet.level;
                p.space_before = 700;
                paras.push(p);
            }
            if !slide.subtitle.is_empty() {
                let mut p = para(&slide.subtitle, 1600, &palette.muted, palette, false);
                p.space_before = 700;
                paras.push(p);
            }
            text_shape(&mut shapes, &mut next_id, "Body", margin, inches(2.25), content_w, inches(4.4), paras);
        }
    }
    shapes
}

/// One picture, already sized, and the relationship that points at its bytes.
struct Picture {
    rid: String,
    name: String,
    alt: String,
    cx: i64,
    cy: i64,
}

fn picture_xml(picture: &Picture, x: i64, y: i64) -> String {
    let alt = escape(&picture.alt);
    format!(
        "<p:pic><p:nvPicPr><p:cNvPr id=\"9\" name=\"{}\" descr=\"{alt}\"/>\
         <p:cNvPicPr><a:picLocks noChangeAspect=\"1\"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>\
         <p:blipFill><a:blip r:embed=\"{}\"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>\
         <p:spPr><a:xfrm><a:off x=\"{x}\" y=\"{y}\"/>\
         <a:ext cx=\"{}\" cy=\"{}\"/></a:xfrm>\
         <a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom></p:spPr></p:pic>",
        escape(&picture.name),
        picture.rid,
        picture.cx,
        picture.cy
    )
}

fn slide_xml(deck: &Deck, slide: &Slide, picture: Option<&Picture>) -> String {
    let mut shapes: String = slide_shapes(deck, slide)
        .iter()
        .map(shape_xml)
        .collect::<Vec<_>>()
        .join("");
    if let Some(picture) = picture {
        shapes.push_str(&picture_xml(picture, inches(0.85), inches(2.05)));
    }
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <p:sld xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
         xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\
         <p:cSld name=\"{}\"><p:spTree><p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/>\
         </p:nvGrpSpPr><p:grpSpPr/>{shapes}</p:spTree></p:cSld>\
         <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>",
        slide.layout().as_str()
    )
}

fn notes_xml(text: &str) -> String {
    let paras = paragraphs_xml(&[para(text, 1200, "000000", &palette_for("slate"), false)]);
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <p:notes xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
         xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\
         <p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/>\
         </p:nvGrpSpPr><p:grpSpPr/>\
         <p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"Notes Placeholder\"/>\
         <p:cNvSpPr><a:spLocks noGrp=\"1\"/></p:cNvSpPr><p:nvPr><p:ph type=\"body\" idx=\"1\"/>\
         </p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{paras}</p:txBody></p:sp>\
         </p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>"
    )
}

fn theme_xml(palette: &Palette) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <a:theme xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" name=\"Loader\">\
         <a:themeElements>\
         <a:clrScheme name=\"Loader\">\
         <a:dk1><a:srgbClr val=\"{}\"/></a:dk1><a:lt1><a:srgbClr val=\"{}\"/></a:lt1>\
         <a:dk2><a:srgbClr val=\"{}\"/></a:dk2><a:lt2><a:srgbClr val=\"{}\"/></a:lt2>\
         <a:accent1><a:srgbClr val=\"{}\"/></a:accent1><a:accent2><a:srgbClr val=\"{}\"/></a:accent2>\
         <a:accent3><a:srgbClr val=\"A9743B\"/></a:accent3><a:accent4><a:srgbClr val=\"6B3F69\"/></a:accent4>\
         <a:accent5><a:srgbClr val=\"2F6B4F\"/></a:accent5><a:accent6><a:srgbClr val=\"B4232C\"/></a:accent6>\
         <a:hlink><a:srgbClr val=\"{}\"/></a:hlink><a:folHlink><a:srgbClr val=\"{}\"/></a:folHlink>\
         </a:clrScheme>\
         <a:fontScheme name=\"Loader\">\
         <a:majorFont><a:latin typeface=\"Calibri Light\"/><a:ea typeface=\"\"/><a:cs typeface=\"\"/></a:majorFont>\
         <a:minorFont><a:latin typeface=\"Calibri\"/><a:ea typeface=\"\"/><a:cs typeface=\"\"/></a:minorFont>\
         </a:fontScheme>\
         <a:fmtScheme name=\"Loader\">\
         <a:fillStyleLst>\
         <a:solidFill><a:srgbClr val=\"{accent}\"/></a:solidFill>\
         <a:solidFill><a:srgbClr val=\"{title}\"/></a:solidFill>\
         <a:solidFill><a:srgbClr val=\"{muted}\"/></a:solidFill>\
         </a:fillStyleLst>\
         <a:lnStyleLst>\
         <a:ln w=\"9525\"><a:solidFill><a:srgbClr val=\"{accent}\"/></a:solidFill></a:ln>\
         <a:ln w=\"19050\"><a:solidFill><a:srgbClr val=\"{title}\"/></a:solidFill></a:ln>\
         <a:ln w=\"25400\"><a:solidFill><a:srgbClr val=\"{muted}\"/></a:solidFill></a:ln>\
         </a:lnStyleLst>\
         <a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle>\
         <a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>\
         <a:bgFillStyleLst>\
         <a:solidFill><a:srgbClr val=\"{background}\"/></a:solidFill>\
         <a:solidFill><a:srgbClr val=\"{background}\"/></a:solidFill>\
         <a:solidFill><a:srgbClr val=\"{background}\"/></a:solidFill>\
         </a:bgFillStyleLst>\
         </a:fmtScheme></a:themeElements></a:theme>",
        palette.title,
        palette.background,
        palette.body,
        palette.background,
        palette.accent,
        palette.muted,
        palette.accent,
        palette.accent,
        accent = palette.accent,
        title = palette.title,
        muted = palette.muted,
        background = palette.background,
    )
}

const CLR_MAP: &str = "<p:clrMap bg1=\"lt1\" tx1=\"dk1\" bg2=\"lt2\" tx2=\"dk2\" \
accent1=\"accent1\" accent2=\"accent2\" accent3=\"accent3\" accent4=\"accent4\" \
accent5=\"accent5\" accent6=\"accent6\" hlink=\"hlink\" folHlink=\"folHlink\"/>";

fn master_xml() -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <p:sldMaster xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
         xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\
         <p:cSld><p:bg><p:bgPr><a:solidFill><a:schemeClr val=\"bg1\"/></a:solidFill>\
         <a:effectLst/></p:bgPr></p:bg><p:spTree><p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/>\
         <p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>\
         {CLR_MAP}\
         <p:sldLayoutIdLst><p:sldLayoutId id=\"2147483649\" r:id=\"rId1\"/></p:sldLayoutIdLst>\
         <p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>"
    )
}

fn layout_xml(background: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <p:sldLayout xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
         xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\" type=\"blank\" preserve=\"1\">\
         <p:cSld name=\"Blank\"><p:bg><p:bgPr><a:solidFill><a:srgbClr val=\"{background}\"/></a:solidFill>\
         <a:effectLst/></p:bgPr></p:bg><p:spTree><p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/>\
         <p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>\
         <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>"
    )
}

fn notes_master_xml() -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <p:notesMaster xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
         xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\
         <p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/>\
         </p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>{CLR_MAP}<p:notesStyle/></p:notesMaster>"
    )
}

/// Build the whole package.
pub fn build(deck: &Deck) -> Result<Package, String> {
    let mut package = Package::new();
    let count = deck.slides.len();

    // Package relationships.
    package.add_rels(
        "",
        &[
            ("rId1".into(), rel::OFFICE_DOCUMENT.into(), "ppt/presentation.xml".into()),
            ("rId2".into(), rel::CORE_PROPERTIES.into(), "docProps/core.xml".into()),
            ("rId3".into(), rel::EXTENDED_PROPERTIES.into(), "docProps/app.xml".into()),
        ],
    );
    package.add_part("docProps/core.xml", CT_CORE, props::core_xml(&deck.title, "Loader"));
    package.add_part(
        "docProps/app.xml",
        CT_APP,
        props::app_xml("Microsoft Office PowerPoint", count),
    );

    // presentation.xml
    let mut presentation = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <p:presentation xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
         xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\
         <p:sldMasterIdLst><p:sldMasterId id=\"2147483648\" r:id=\"rId1\"/></p:sldMasterIdLst>\
         <p:sldIdLst>",
    );
    for index in 0..count {
        presentation.push_str(&format!(
            "<p:sldId id=\"{}\" r:id=\"rId{}\"/>",
            256 + index,
            index + 2
        ));
    }
    presentation.push_str(&format!(
        "</p:sldIdLst><p:sldSz cx=\"{SLIDE_W}\" cy=\"{SLIDE_H}\"/>\
         <p:notesSz cx=\"6858000\" cy=\"9144000\"/><p:defaultTextStyle/></p:presentation>"
    ));
    package.add_part("ppt/presentation.xml", CT_PRESENTATION, presentation);

    let mut presentation_rels = vec![
        ("rId1".to_string(), rel::SLIDE_MASTER.to_string(), "slideMasters/slideMaster1.xml".to_string()),
    ];
    for index in 0..count {
        presentation_rels.push((
            format!("rId{}", index + 2),
            rel::SLIDE.to_string(),
            format!("slides/slide{}.xml", index + 1),
        ));
    }
    let tail = count + 2;
    presentation_rels.push((format!("rId{tail}"), rel::THEME.to_string(), "theme/theme1.xml".into()));
    presentation_rels.push((format!("rId{}", tail + 1), rel::PRES_PROPS.to_string(), "presProps.xml".into()));
    presentation_rels.push((format!("rId{}", tail + 2), rel::VIEW_PROPS.to_string(), "viewProps.xml".into()));
    presentation_rels.push((format!("rId{}", tail + 3), rel::TABLE_STYLES.to_string(), "tableStyles.xml".into()));
    package.add_rels("ppt/presentation.xml", &presentation_rels);

    package.add_part("ppt/presProps.xml", CT_PRES_PROPS, props::EMPTY_PRES_PROPS);
    package.add_part("ppt/viewProps.xml", CT_VIEW_PROPS, props::EMPTY_VIEW_PROPS);
    package.add_part("ppt/tableStyles.xml", CT_TABLE_STYLES, props::EMPTY_TABLE_STYLES);
    package.add_part("ppt/theme/theme1.xml", CT_THEME, theme_xml(&deck.palette));

    package.add_part("ppt/slideMasters/slideMaster1.xml", CT_SLIDE_MASTER, master_xml());
    package.add_rels(
        "ppt/slideMasters/slideMaster1.xml",
        &[
            ("rId1".into(), rel::SLIDE_LAYOUT.into(), "../slideLayouts/slideLayout1.xml".into()),
            ("rId2".into(), rel::THEME.into(), "../theme/theme1.xml".into()),
        ],
    );
    package.add_part(
        "ppt/slideLayouts/slideLayout1.xml",
        CT_SLIDE_LAYOUT,
        layout_xml(&deck.palette.background),
    );
    package.add_rels(
        "ppt/slideLayouts/slideLayout1.xml",
        &[("rId1".into(), rel::SLIDE_MASTER.into(), "../slideMasters/slideMaster1.xml".into())],
    );
    package.add_part("ppt/notesMasters/notesMaster1.xml", CT_NOTES_MASTER, notes_master_xml());
    package.add_rels(
        "ppt/notesMasters/notesMaster1.xml",
        &[("rId1".into(), rel::THEME.into(), "../theme/theme1.xml".into())],
    );

    for (index, slide) in deck.slides.iter().enumerate() {
        let number = index + 1;
        let mut picture = None;
        let mut slide_rels = vec![
            (
                "rId1".to_string(),
                rel::SLIDE_LAYOUT.to_string(),
                "../slideLayouts/slideLayout1.xml".to_string(),
            ),
            (
                "rId2".to_string(),
                rel::NOTES_SLIDE.to_string(),
                format!("../notesSlides/notesSlide{number}.xml"),
            ),
        ];
        if !slide.image.is_empty() {
            let bytes = std::fs::read(&slide.image).map_err(|error| {
                format!("could not read the image \"{}\": {error}", slide.image)
            })?;
            let Some(kind) = crate::document::image_kind(&bytes) else {
                return Err(format!(
                    "\"{}\" is not a PNG or a JPEG, so it cannot go on a slide",
                    slide.image
                ));
            };
            let Some(natural) = crate::document::image_size(&bytes) else {
                return Err(format!(
                    "\"{}\" is a {kind} with no readable size, so it cannot be laid out",
                    slide.image
                ));
            };
            let name = slide
                .image
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or("image")
                .to_string();
            let (cx, cy) = picture_extent(natural);
            picture = Some(Picture {
                rid: "rId3".to_string(),
                name,
                alt: slide.image_alt.clone(),
                cx,
                cy,
            });
            slide_rels.push((
                "rId3".to_string(),
                rel::IMAGE.to_string(),
                format!("../media/image{number}.{kind}"),
            ));
            package.add_part(
                &format!("ppt/media/image{number}.{kind}"),
                if kind == "png" { "image/png" } else { "image/jpeg" },
                bytes,
            );
        }
        package.add_part(
            &format!("ppt/slides/slide{number}.xml"),
            CT_SLIDE,
            slide_xml(deck, slide, picture.as_ref()),
        );
        package.add_rels(&format!("ppt/slides/slide{number}.xml"), &slide_rels);
        let notes = if slide.notes.is_empty() { " " } else { &slide.notes };
        package.add_part(
            &format!("ppt/notesSlides/notesSlide{number}.xml"),
            CT_NOTES_SLIDE,
            notes_xml(notes),
        );
        package.add_rels(
            &format!("ppt/notesSlides/notesSlide{number}.xml"),
            &[
                (
                    "rId1".into(),
                    rel::NOTES_MASTER.into(),
                    "../notesMasters/notesMaster1.xml".into(),
                ),
                (
                    "rId2".into(),
                    rel::SLIDE.into(),
                    format!("../slides/slide{number}.xml"),
                ),
            ],
        );
    }

    Ok(package)
}

/// The box a slide picture is drawn in: the full content width, unless that
/// would make it taller than the space under the title.
fn picture_extent(natural: (u32, u32)) -> (i64, i64) {
    let max_cx = SLIDE_W - 2 * inches(0.85);
    let max_cy = inches(3.9);
    let mut cx = max_cx;
    let mut cy = cx * natural.1 as i64 / natural.0 as i64;
    if cy > max_cy {
        cx = cx * max_cy / cy;
        cy = max_cy;
    }
    (cx.max(1), cy.max(1))
}

/// Write the deck, and refuse to keep a package a viewer would repair.
pub fn write(deck: &Deck, path: &Path) -> Result<Written, String> {
    let package = build(deck)?;
    write_checked(&package, path, "deck")?;
    let bytes = std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
    Ok(Written {
        slides: deck.slides.len(),
        bytes,
        outline: deck
            .slides
            .iter()
            .enumerate()
            .map(|(index, slide)| {
                format!(
                    "{}. {} [{}]",
                    index + 1,
                    if slide.title.is_empty() { "(untitled)" } else { &slide.title },
                    slide.layout().as_str()
                )
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn deck() -> Deck {
        parse(&json!({
            "title": "Quarterly review",
            "subtitle": "Board, March",
            "theme": "sand",
            "slides": [
                {"layout": "bullets", "kicker": "Problem", "title": "Growth stalled", "bullets": ["Churn rose", "  NPS fell", "**Speed** matters"]},
                {"layout": "stats", "title": "By the numbers", "metrics": [{"value": "18%", "label": "churn"}, {"value": "£1.2m", "label": "revenue"}]},
                {"layout": "columns", "title": "Options", "columns": [{"heading": "Build", "bullets": ["Slow"]}, {"heading": "Buy", "bullets": ["Costly"]}]},
                {"layout": "quote", "quote": "Speed is the moat", "attribution": "Founder"}
            ]
        }))
        .unwrap()
    }

    #[test]
    fn a_deck_without_a_cover_gets_one() {
        let deck = deck();
        assert!(deck.title_slide_added);
        assert_eq!(deck.slides[0].layout(), Layout::Title);
        assert_eq!(deck.slides.len(), 5);
    }

    #[test]
    fn an_unknown_layout_draws_as_bullets() {
        let deck = parse(&json!({"title": "x", "slides": [{"layout": "two_column", "title": "t", "columns": [{"heading": "a"}]}]})).unwrap();
        assert_eq!(deck.slides[1].layout(), Layout::Columns);
        let deck = parse(&json!({"title": "x", "slides": [{"layout": "nonsense", "title": "t", "bullets": ["a"]}]})).unwrap();
        assert_eq!(deck.slides[1].layout(), Layout::Bullets);
    }

    #[test]
    fn too_many_bullets_become_continuation_slides() {
        let bullets: Vec<String> = (0..9).map(|index| format!("line {index}")).collect();
        let deck = parse(&json!({"title": "x", "slides": [{"layout": "bullets", "title": "Many", "bullets": bullets}]})).unwrap();
        let bullet_slides: Vec<&Slide> = deck.slides.iter().filter(|s| s.layout() == Layout::Bullets).collect();
        assert_eq!(bullet_slides.len(), 2);
        assert!(bullet_slides[1].title.contains("(cont.)"));
    }

    #[test]
    fn the_written_package_holds_together() {
        let root = std::env::temp_dir().join(format!("jynuu-deck-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("deck.pptx");
        let written = write(&deck(), &path).unwrap();
        assert_eq!(written.slides, 5);
        assert!(crate::ooxml::problems(&path).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}
