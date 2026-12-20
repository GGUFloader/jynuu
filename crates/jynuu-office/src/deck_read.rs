//! Reading a `.pptx` back into the deck model the writer emits.
//!
//! `revise_presentation` has to change a deck the user already has, so this is
//! the inverse of `deck::write`, not a general PowerPoint reader. Every slide
//! names its layout on `p:cSld`, and every box the writer draws has a name
//! ("Title", "Body", "Metric 2"), so the layout and its parts come back without
//! guessing. Anything else - a picture, a table, a grouped shape, a placeholder
//! this build did not draw - is refused by name: a rewrite that dropped the
//! slide's photograph would be worse than saying no.

use crate::deck::{Bullet, Column, Deck, Layout, Metric, Slide, Step};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

pub fn read(path: &Path) -> Result<Deck, String> {
    let parts = parts(path)?;
    let order = slide_order(&parts, path)?;
    let mut slides = Vec::new();
    for (number, part) in order.iter().enumerate() {
        let xml = text(&parts, part, path)?;
        slides.push(slide(number + 1, part, &xml, &parts, path)?);
    }
    if slides.is_empty() {
        return Err(format!("{} has no slides", path.display()));
    }

    let first = slides.first();
    let cover = first.is_some_and(|slide| slide.layout == Some(Layout::Title));
    let title = if cover {
        first.map(|slide| slide.title.clone()).unwrap_or_default()
    } else {
        path.file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_else(|| "Presentation".to_string())
    };
    let subtitle = if cover {
        first.map(|slide| slide.subtitle.clone()).unwrap_or_default()
    } else {
        String::new()
    };
    let theme = theme_name(&parts);

    Ok(Deck {
        title,
        subtitle,
        palette: crate::deck::palette_for(&theme),
        theme,
        slides,
        title_slide_added: cover,
        clipped: Vec::new(),
        design_notes: Vec::new(),
    })
}

/// One slide's boxes, by the names the writer gives them.
struct Shape {
    name: String,
    paras: Vec<Para>,
}

struct Para {
    text: String,
    bullet: bool,
    level: u8,
}

fn slide(
    number: usize,
    part: &str,
    xml: &str,
    parts: &BTreeMap<String, Vec<u8>>,
    path: &Path,
) -> Result<Slide, String> {
    for (marker, what) in [
        ("<p:pic", "a picture"),
        ("<p:graphicFrame", "a table or chart"),
        ("<p:grpSp>", "a grouped shape"),
        ("<p:ph", "a placeholder"),
    ] {
        if xml.contains(marker) {
            return Err(format!(
                "slide {number} of {} has {what}, which revise_presentation cannot carry across a rewrite",
                path.display()
            ));
        }
    }

    let name = tag_attribute(xml, "p:cSld", "name").unwrap_or_default();
    let Some(layout) = layout_of(&name) else {
        return Err(format!(
            "slide {number} of {} was not drawn by this build (its layout is \"{name}\"), so it cannot be rewritten",
            path.display()
        ));
    };
    let shapes = shapes(xml);
    let named = |name: &str| shapes.iter().find(|shape| shape.name == name);
    let text_of = |name: &str| {
        named(name)
            .and_then(|shape| shape.paras.first())
            .map(|para| para.text.clone())
            .unwrap_or_default()
    };

    let mut slide = Slide {
        layout: Some(layout),
        ..Slide::default()
    };
    slide.kicker = text_of("Kicker");
    slide.title = text_of("Title");

    match layout {
        Layout::Title | Layout::Section | Layout::Closing => {
            slide.subtitle = text_of("Subtitle");
        }
        // A picture slide is refused before it gets here (there is no honest
        // way to carry a `p:pic` through a rewrite yet), so it has nothing left
        // to read.
        Layout::Image => {}
        Layout::Bullets => {
            if let Some(body) = named("Body") {
                for para in &body.paras {
                    if para.bullet {
                        slide.bullets.push(Bullet {
                            text: para.text.clone(),
                            level: para.level,
                        });
                    } else {
                        slide.subtitle = para.text.clone();
                    }
                }
            }
        }
        Layout::Quote => {
            let quote = text_of("Quote");
            slide.quote = quote
                .trim_start_matches('\u{201c}')
                .trim_end_matches('\u{201d}')
                .to_string();
            slide.attribution = text_of("Attribution")
                .trim_start_matches('\u{2014}')
                .trim()
                .to_string();
        }
        Layout::Stats => {
            slide.metrics = numbered(&shapes, "Metric ")
                .into_iter()
                .map(|paras| Metric {
                    value: paras.first().map(|para| para.text.clone()).unwrap_or_default(),
                    label: paras.get(1).map(|para| para.text.clone()).unwrap_or_default(),
                })
                .collect();
        }
        Layout::Steps => {
            slide.steps = numbered(&shapes, "Step ")
                .into_iter()
                .map(|paras| Step {
                    // The writer prefixes the number; the model carries the title.
                    title: paras
                        .first()
                        .map(|para| strip_leading_number(&para.text))
                        .unwrap_or_default(),
                    detail: paras.get(1).map(|para| para.text.clone()).unwrap_or_default(),
                })
                .collect();
        }
        Layout::Columns => {
            slide.columns = numbered(&shapes, "Column ")
                .into_iter()
                .map(|paras| {
                    let mut iter = paras.into_iter();
                    let heading = iter
                        .next()
                        .map(|para| para.text.clone())
                        .unwrap_or_default();
                    Column {
                        heading,
                        bullets: iter
                            .map(|para| Bullet {
                                text: para.text.clone(),
                                level: para.level,
                            })
                            .collect(),
                    }
                })
                .collect();
        }
    }

    slide.notes = notes(part, parts, path)?;
    Ok(slide)
}

fn layout_of(name: &str) -> Option<Layout> {
    match name.trim().to_ascii_lowercase().as_str() {
        "title" => Some(Layout::Title),
        "section" => Some(Layout::Section),
        "bullets" => Some(Layout::Bullets),
        "columns" => Some(Layout::Columns),
        "quote" => Some(Layout::Quote),
        "stats" => Some(Layout::Stats),
        "steps" => Some(Layout::Steps),
        "closing" => Some(Layout::Closing),
        "image" => Some(Layout::Image),
        _ => None,
    }
}

/// Every shape whose name starts with `prefix`, in the order they sit on the
/// slide.
fn numbered(shapes: &[Shape], prefix: &str) -> Vec<Vec<Para>> {
    shapes
        .iter()
        .filter(|shape| shape.name.starts_with(prefix))
        .map(|shape| shape.paras.iter().map(clone_para).collect())
        .collect()
}

fn clone_para(para: &Para) -> Para {
    Para {
        text: para.text.clone(),
        bullet: para.bullet,
        level: para.level,
    }
}

fn strip_leading_number(text: &str) -> String {
    let trimmed = text.trim_start();
    let digits: String = trimmed.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() {
        return text.to_string();
    }
    trimmed[digits.len()..].trim_start().to_string()
}

fn shapes(xml: &str) -> Vec<Shape> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<p:sp>") {
        let after = &rest[start..];
        let Some(end) = after.find("</p:sp>") else { break };
        let body = &after[..end];
        let name = tag_attribute(body, "p:cNvPr", "name").unwrap_or_default();
        let mut paras = Vec::new();
        let mut cursor = body;
        while let Some(open) = cursor.find("<a:p>") {
            let paragraph = &cursor[open..];
            let Some(close) = paragraph.find("</a:p>") else {
                break;
            };
            let para = &paragraph[..close];
            let text = all_text(para);
            if !text.trim().is_empty() {
                paras.push(Para {
                    text: text.trim().to_string(),
                    bullet: para.contains("<a:buChar"),
                    level: indent_level(para),
                });
            }
            cursor = &paragraph[close + "</a:p>".len()..];
        }
        out.push(Shape { name, paras });
        rest = &after[end + "</p:sp>".len()..];
    }
    out
}

/// `marL` is the indentation the writer set for the bullet level: one step per
/// 260,000 EMU, with the first level already indented by one.
fn indent_level(paragraph: &str) -> u8 {
    let Some(start) = paragraph.find("marL=\"") else {
        return 0;
    };
    let after = &paragraph[start + "marL=\"".len()..];
    let Some(end) = after.find('"') else {
        return 0;
    };
    let value: i64 = after[..end].parse().unwrap_or(0);
    ((value / 260_000) - 1).clamp(0, 2) as u8
}

fn all_text(xml: &str) -> String {
    let mut text = String::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<a:t>") {
        let after = &rest[start + "<a:t>".len()..];
        let Some(end) = after.find("</a:t>") else { break };
        text.push_str(&unescape(&after[..end]));
        rest = &after[end + "</a:t>".len()..];
    }
    text
}

/// `ppt/slides/slideN.xml` in presentation order, following the rels.
fn slide_order(parts: &BTreeMap<String, Vec<u8>>, path: &Path) -> Result<Vec<String>, String> {
    let presentation = text(parts, "ppt/presentation.xml", path)?;
    let rels = text(parts, "ppt/_rels/presentation.xml.rels", path)?;
    let mut targets = BTreeMap::new();
    let mut rest = rels.as_str();
    while let Some(start) = rest.find("<Relationship ") {
        let after = &rest[start..];
        let Some(end) = after.find("/>") else { break };
        if let (Some(id), Some(target)) = (
            attribute(&after[..end], "Id"),
            attribute(&after[..end], "Target"),
        ) {
            targets.insert(id, target);
        }
        rest = &after[end + 2..];
    }

    let mut order = Vec::new();
    let mut cursor = presentation.as_str();
    while let Some(start) = cursor.find("<p:sldId ") {
        let after = &cursor[start..];
        let Some(end) = after.find("/>") else { break };
        let tag = &after[..end];
        let id = attribute(tag, "r:id").or_else(|| attribute(tag, "id"));
        if let Some(target) = id.and_then(|id| targets.get(&id).cloned()) {
            let part = target.trim_start_matches('/');
            order.push(if part.starts_with("ppt/") {
                part.to_string()
            } else {
                format!("ppt/{part}")
            });
        }
        cursor = &after[end + 2..];
    }
    if order.is_empty() {
        return Err(format!("{} lists no slides", path.display()));
    }
    Ok(order)
}

/// The notes of one slide, as the writer stored them.
fn notes(
    part: &str,
    parts: &BTreeMap<String, Vec<u8>>,
    path: &Path,
) -> Result<String, String> {
    let rels = crate::ooxml::rels_for_part(part);
    let Ok(xml) = text(parts, &rels, path) else {
        return Ok(String::new());
    };
    let mut rest = xml.as_str();
    while let Some(start) = rest.find("<Relationship ") {
        let after = &rest[start..];
        let Some(end) = after.find("/>") else { break };
        let tag = &after[..end];
        if attribute(tag, "Type").is_some_and(|kind| kind.ends_with("/notesSlide")) {
            if let Some(target) = attribute(tag, "Target") {
                let name = crate::ooxml::resolve_target(part, &target);
                if let Ok(notes) = text(parts, &name, path) {
                    return Ok(all_text(&notes).trim().to_string());
                }
            }
        }
        rest = &after[end + 2..];
    }
    Ok(String::new())
}

/// Which theme the writer used, from the accent colour it put in the theme.
fn theme_name(parts: &BTreeMap<String, Vec<u8>>) -> String {
    let Some(data) = parts.get("ppt/theme/theme1.xml") else {
        return "slate".to_string();
    };
    let xml = String::from_utf8_lossy(data).to_string();
    let accent = xml
        .find("<a:accent1>")
        .and_then(|start| xml[start..].find("val=\"").map(|offset| start + offset + 5))
        .and_then(|start| xml[start..].find('"').map(|end| xml[start..start + end].to_string()))
        .unwrap_or_default();
    for theme in ["slate", "sand", "plum", "ink"] {
        if crate::deck::palette_for(theme).accent == accent {
            return theme.to_string();
        }
    }
    "slate".to_string()
}

fn text(parts: &BTreeMap<String, Vec<u8>>, name: &str, path: &Path) -> Result<String, String> {
    parts
        .get(name)
        .map(|data| String::from_utf8_lossy(data).to_string())
        .ok_or_else(|| format!("{} has no {name}", path.display()))
}

fn parts(path: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let file = std::fs::File::open(path)
        .map_err(|error| format!("cannot open {}: {error}", path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|error| format!("{} is not a .pptx package: {error}", path.display()))?;
    let mut parts = BTreeMap::new();
    for index in 0..archive.len() {
        let mut entry = archive
            .by_index(index)
            .map_err(|error| format!("unreadable zip entry: {error}"))?;
        if entry.name().ends_with('/') {
            continue;
        }
        let mut data = Vec::new();
        entry
            .read_to_end(&mut data)
            .map_err(|error| format!("{} is truncated: {error}", path.display()))?;
        parts.insert(entry.name().to_string(), data);
    }
    Ok(parts)
}

/// The first attribute of the first `<tag …>` in `xml`.
fn tag_attribute(xml: &str, tag: &str, key: &str) -> Option<String> {
    let open = format!("<{tag}");
    let start = xml.find(&open)?;
    let after = &xml[start..];
    let end = after.find('>')?;
    attribute(&after[..end], key)
}

fn attribute(tag: &str, key: &str) -> Option<String> {
    let start = tag.find(&format!("{key}=\""))? + key.len() + 2;
    let after = &tag[start..];
    let end = after.find('"')?;
    Some(unescape(&after[..end]))
}

fn unescape(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}
