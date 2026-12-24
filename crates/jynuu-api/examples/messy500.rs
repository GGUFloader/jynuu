//! Dev harness for the "500 messy files" scenario.
//!
//! Subcommands:
//!   gen <dir> <count>                  write deterministic messy files (real docx/xlsx/pptx/pdf plus text) + <dir>.manifest.json
//!   run <ws_url> <workspace> <prompt> <report.json> <max_secs> <full_access> <effort>
//!   snapshot <dir> <out.json>          list non-scratch files and their MF500 markers
//!   verify <manifest.json> <dir> <out.json> [output_dir]  check originals are intact and every copy matches its original

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio_tungstenite::tungstenite::Message;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 16
    }
    fn pick<'a>(&mut self, items: &'a [&'static str]) -> &'static str {
        items[(self.next() as usize) % items.len()]
    }
}

const WORDS: &[&str] = &[
    "invoice", "report", "notes", "budget", "summary", "draft", "meeting", "contract",
    "proposal", "receipt", "schedule", "plan", "memo", "statement", "agenda", "brief",
    "scan", "export", "photo", "video", "track", "mix", "demo", "archive", "backup",
    "script", "query", "config", "slides", "deck", "presentation", "letter", "resume",
];

const EXT_GROUPS: &[(&str, &[&str])] = &[
    (".pdf", &["pdf"]),
    (".docx", &["docx"]),
    (".xlsx", &["xlsx"]),
    (".pptx", &["pptx"]),
    (".md", &["md"]),
    (".txt", &["txt"]),
    (".csv", &["csv"]),
    (".png", &["png"]),
    (".jpg", &["jpg"]),
    (".jpeg", &["jpeg"]),
    (".gif", &["gif"]),
    (".mp4", &["mp4"]),
    (".mov", &["mov"]),
    (".mp3", &["mp3"]),
    (".wav", &["wav"]),
    (".zip", &["zip"]),
    (".rar", &["rar"]),
    (".7z", &["7z"]),
    (".json", &["json"]),
    (".rs", &["rs"]),
    (".toml", &["toml"]),
    (".html", &["html"]),
];

/// Document topics: a short title and the line the file is about. The title
/// words appear in the body, so a generated name can be checked against it.
const BASE_TITLES: &[(&str, &str)] = &[
    ("Warehouse Lease", "Lease terms, monthly rent and renewal options for the storage depot"),
    ("Onboarding Checklist", "Steps and documents a new supplier must complete before the first order"),
    ("Cash Flow Forecast", "Projected income and spending for the coming quarter"),
    ("Sales Report", "Regional revenue, units sold and growth against last year"),
    ("Travel Policy", "Rules for booking flights, hotels and expense claims"),
    ("Security Audit", "Findings from the access review and firewall inspection"),
    ("Training Schedule", "Workshop dates, rooms and instructors for new staff"),
    ("Supplier Contract", "Delivery terms, pricing and termination clauses"),
    ("Payroll Summary", "Salaries, tax withholdings and pension contributions"),
    ("Site Inspection", "Safety notes and repair tasks from the factory walk"),
    ("Marketing Plan", "Campaign calendar, budget and target audiences"),
    ("Expense Claim", "Receipts, mileage and client dinner costs"),
    ("Product Roadmap", "Release milestones and feature priorities for next year"),
    ("Meeting Minutes", "Decisions, action items and owners from the review"),
    ("Budget Review", "Actual spending against the approved annual budget"),
    ("Risk Register", "Open risks, owners and mitigation actions"),
    ("Client Proposal", "Scope, timeline and fee estimate for the project"),
    ("Inventory Count", "Stock levels counted in the warehouse at month end"),
    ("Hiring Notes", "Interview feedback and candidate scoring"),
    ("Maintenance Log", "Repairs and inspections completed on the equipment"),
];

const QUALIFIERS: &[&str] = &["North", "South", "East", "West", "Harbour", "Riverside", "2024", "2025"];

fn messy_name(rng: &mut Lcg, index: usize, ext: &str) -> String {
    let w1 = rng.pick(WORDS);
    let w2 = rng.pick(WORDS);
    let junk = rng.next() % 10;
    let sep = [" ", "_", "-", "  ", "__", ". "][(rng.next() as usize) % 6];
    let mut stem = match junk {
        0 => format!("{w1}{sep}{w2} FINAL FINAL v{}", 1 + rng.next() % 9),
        1 => format!("{w1} ({}, copy)", 1 + rng.next() % 99),
        2 => format!("IMG_{}02{:02}_{:04}", rng.next() % 20, rng.next() % 28 + 1, rng.next() % 9000),
        3 => format!("Screenshot 2024-{:02}-{:02} at {}.{}.{}", rng.next() % 12 + 1, rng.next() % 28 + 1, 10 + rng.next() % 12, rng.next() % 60, rng.next() % 60),
        4 => format!("DL-{:07}", 10_000_000 + rng.next() % 89_000_000),
        5 => format!("untitled ({})({})", 1 + rng.next() % 40, 1 + rng.next() % 10),
        6 => format!("{}---{}---old copy---v{}", w1.to_uppercase(), w2.to_uppercase(), rng.next() % 5),
        7 => format!("{}.asdf.qwerty.{}", w1, index % 17),
        8 => format!("{}_{}_{}", w1, w2, "x".repeat(1 + (rng.next() % 4) as usize)),
        _ => format!("{} {} {}", w1, w2, ["final", "new", "real", "latest", "use this", "v2"][rng.next() as usize % 6]),
    };
    // Guarantee uniqueness in the messy stem while keeping messy shapes.
    stem.push_str(&format!("_{index:04}"));
    format!("{stem}{ext}")
}

fn other(message: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Other, message.into())
}

/// Write one file in a format `jynuu_office::peek` can actually read (a real
/// docx/xlsx/pptx/pdf with a title and body text), or synthetic bytes for the
/// binary formats peek does not understand.
fn write_body(
    path: &Path,
    ext: &str,
    title: &str,
    sentence: &str,
    marker: &str,
    amount: u64,
) -> std::io::Result<()> {
    match ext {
        "docx" => {
            let doc = jynuu_office::document::parse(&json!({
                "title": title,
                "doc_type": "report",
                "blocks": [
                    {"kind": "heading", "text": title},
                    {"kind": "paragraph", "text": sentence},
                    {"kind": "paragraph", "text": format!("Reference: {marker}")}
                ]
            }))
            .map_err(other)?;
            jynuu_office::document::write(&doc, path).map(|_| ()).map_err(other)
        }
        "xlsx" => {
            let book = jynuu_office::workbook::parse(&json!({
                "title": title,
                "workbook_type": "budget",
                "currency": "$",
                "sheets": [{
                    "name": "Summary",
                    "columns": ["Description", "Amount"],
                    "rows": [
                        [sentence, amount],
                        [format!("Reference {marker}"), 1]
                    ]
                }]
            }))
            .map_err(other)?;
            jynuu_office::workbook::write(&book, path).map(|_| ()).map_err(other)
        }
        "pptx" => {
            let deck = jynuu_office::deck::parse(&json!({
                "title": title,
                "subtitle": sentence,
                "slides": [{
                    "layout": "bullets",
                    "title": title,
                    "bullets": [sentence, format!("Reference {marker}")]
                }]
            }))
            .map_err(other)?;
            jynuu_office::deck::write(&deck, path).map(|_| ()).map_err(other)
        }
        "pdf" => {
            let blocks = vec![
                jynuu_office::pdf::PdfBlock::Heading(1, title.to_string()),
                jynuu_office::pdf::PdfBlock::Para(sentence.to_string()),
                jynuu_office::pdf::PdfBlock::Para(format!("Reference: {marker}")),
            ];
            jynuu_office::pdf::export_blocks(&blocks, title, "a4", path)
                .map(|_| ())
                .map_err(other)
        }
        "md" => std::fs::write(path, format!("# {title}\n\n{sentence}\n\nReference: {marker}\n")),
        "txt" => std::fs::write(path, format!("{title}\n\n{sentence}\n\nReference: {marker}\n")),
        "csv" => std::fs::write(
            path,
            format!("section,detail\n{title},\"{sentence}\"\nReference,{marker}\n"),
        ),
        "json" => std::fs::write(
            path,
            serde_json::to_vec_pretty(&json!({
                "title": title,
                "marker": marker,
                "summary": sentence,
                "amount": amount,
            }))
            .unwrap_or_default(),
        ),
        "rs" => std::fs::write(
            path,
            format!("// {title}\n// {sentence}\n// Reference: {marker}\n\npub fn title() -> &'static str {{\n    \"{title}\"\n}}\n"),
        ),
        "toml" => std::fs::write(
            path,
            format!("title = \"{title}\"\nsummary = \"{sentence}\"\nmarker = \"{marker}\"\n"),
        ),
        "html" => std::fs::write(
            path,
            format!("<!doctype html>\n<html><head><title>{title}</title></head>\n<body><h1>{title}</h1><p>{sentence}</p><p>Reference: {marker}</p></body></html>\n"),
        ),
        _ => std::fs::write(
            path,
            format!("SYNTHETIC-BINARY {marker} payload-{amount:016x} end\n"),
        ),
    }
}

fn generate(root: &Path, count: usize) -> std::io::Result<Value> {
    std::fs::create_dir_all(root)?;
    let mut rng = Lcg(0x5eed_500);
    let mut entries = Vec::new();
    let mut used = std::collections::HashSet::new();
    for index in 0..count {
        let ext = EXT_GROUPS[(index * 7 + (rng.next() as usize) % 5) % EXT_GROUPS.len()].0;
        let mut name = messy_name(&mut rng, index, ext);
        while !used.insert(name.to_ascii_lowercase()) {
            name = format!("{name}.bak");
        }
        let marker = format!("MF500-{index:04}");
        let (base_title, base_line) = BASE_TITLES[index % BASE_TITLES.len()];
        let qualifier = QUALIFIERS[(index / BASE_TITLES.len()) % QUALIFIERS.len()];
        let title = format!("{qualifier} {base_title}");
        let sentence = format!("{title}: {base_line}. Prepared for the {qualifier} team, reference {marker}.");
        let amount = 100 + (rng.next() % 9000);
        let path = root.join(&name);
        write_body(&path, ext.trim_start_matches('.'), &title, &sentence, &marker, amount)?;
        let bytes = std::fs::metadata(&path)?.len();
        entries.push(json!({"path": name, "bytes": bytes, "marker": marker, "title": title}));
    }
    let manifest = json!({
        "root": root.display().to_string(),
        "count": count,
        "files": entries,
    });
    std::fs::write(
        root.with_extension("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )?;
    Ok(manifest)
}

fn is_scratch(name: &str) -> bool {
    matches!(name, ".jynuu" | "_backups" | ".git" | ".jynuu-tools.json")
}

fn collect_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(read) = std::fs::read_dir(&dir) else { continue };
        for entry in read.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') && name != "." {
                continue;
            }
            if depth == 0 && is_scratch(&name) {
                continue;
            }
            let Ok(kind) = entry.file_type() else { continue };
            if kind.is_dir() {
                if depth < 6 {
                    stack.push((entry.path(), depth + 1));
                }
            } else if kind.is_file() {
                out.push(entry.path());
            }
        }
    }
    out.sort();
    out
}

fn extract_markers(hay: &str) -> Vec<String> {
    let mut markers: Vec<String> = Vec::new();
    let mut rest = hay;
    while let Some(pos) = rest.find("MF500-") {
        let candidate: String = rest[pos..].chars().take(10).collect();
        if candidate.len() == 10 && candidate[6..].chars().all(|c| c.is_ascii_digit()) {
            if !markers.contains(&candidate) {
                markers.push(candidate.clone());
            }
            rest = &rest[pos + 10..];
        } else {
            rest = &rest[pos + 6..];
        }
    }
    markers
}

/// Markers inside one file: the readable text peek extracts (docx/xlsx/pptx/
/// pdf are zipped or encoded, so their raw bytes do not show the marker) plus
/// the raw bytes as a fallback for plain and synthetic binary files.
fn file_markers(path: &Path, bytes: &[u8]) -> Vec<String> {
    let mut hay = String::new();
    if let Some(peek) = jynuu_office::peek::peek(path) {
        hay.push_str(&peek.titles.join(" "));
        hay.push('\n');
        hay.push_str(&peek.text);
        hay.push('\n');
    }
    hay.push_str(&String::from_utf8_lossy(&bytes[..bytes.len().min(262_144)]));
    extract_markers(&hay)
}

fn snapshot(root: &Path) -> Value {
    let mut files = Vec::new();
    let mut marker_map: HashMap<String, Vec<String>> = HashMap::new();
    let mut root_files = 0usize;
    let mut by_top_folder: BTreeMap<String, usize> = BTreeMap::new();
    for path in collect_files(root) {
        let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
        if !rel.contains('/') {
            root_files += 1;
        }
        let top = rel.split('/').next().unwrap_or("").to_string();
        *by_top_folder.entry(top).or_insert(0) += 1;
        let bytes = std::fs::read(&path).unwrap_or_default();
        let markers = file_markers(&path, &bytes);
        for m in &markers {
            marker_map.entry(m.clone()).or_default().push(rel.clone());
        }
        files.push(json!({"path": rel, "bytes": bytes.len(), "markers": markers}));
    }
    json!({
        "root": root.display().to_string(),
        "total_files": files.len(),
        "root_files": root_files,
        "by_top_folder": by_top_folder,
        "marker_locations": marker_map,
        "files": files,
    })
}

async fn run_ws(
    ws_url: &str,
    workspace: &str,
    prompt: &str,
    report_path: &Path,
    max_secs: u64,
    full_access: bool,
    effort: &str,
) {
    let (mut socket, _) = tokio_tungstenite::connect_async(ws_url)
        .await
        .expect("connect to /ws");
    let start = json!({
        "type": "agent_start",
        "message": prompt,
        "workspace": workspace,
        "preset": "general",
        "reasoning_effort": effort,
        "full_access": full_access,
        "temperature": 0.2,
        "max_tokens": 8192,
    });
    socket
        .send(Message::Text(start.to_string()))
        .await
        .expect("send agent_start");

    let started = Instant::now();
    let deadline = started + Duration::from_secs(max_secs);
    let mut model_calls = 0usize;
    let mut tool_calls: BTreeMap<String, usize> = BTreeMap::new();
    let mut tool_ok: BTreeMap<String, usize> = BTreeMap::new();
    let mut tool_fail: BTreeMap<String, usize> = BTreeMap::new();
    let mut approvals = 0usize;
    let mut notices: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut answer = String::new();
    let mut tokens_used = 0u64;
    let mut completed = false;
    let mut paused = false;
    let mut cancelled = false;
    let mut timed_out = false;
    let mut first_actions: Vec<Value> = Vec::new();
    let mut last_progress_write = Instant::now();

    macro_rules! write_report { ($done:expr) => {{ let done = $done;
        let snap = snapshot(Path::new(workspace));
        let value = json!({
            "done": done,
            "completed": completed,
            "paused": paused,
            "cancelled": cancelled,
            "timed_out": timed_out,
            "wall_ms": started.elapsed().as_millis(),
            "model_calls_started": model_calls,
            "tool_calls": tool_calls,
            "tool_ok": tool_ok,
            "tool_fail": tool_fail,
            "approvals": approvals,
            "tokens_used_reported": tokens_used,
            "answer": answer,
            "notices": notices.iter().take(40).collect::<Vec<_>>(),
            "errors": errors,
            "first_actions": first_actions,
            "current_root_files": snap["root_files"],
            "current_total_files": snap["total_files"],
            "current_by_top_folder": snap["by_top_folder"],
        });
        let tmp = report_path.with_extension("json.tmp");
        let _ = std::fs::write(&tmp, serde_json::to_vec_pretty(&value).unwrap());
        let _ = std::fs::rename(&tmp, report_path);
    }} }


    loop {
        let now = Instant::now();
        if now >= deadline {
            timed_out = true;
            let _ = socket.send(Message::Text(json!({"type": "stop"}).to_string())).await;
            tokio::time::sleep(Duration::from_secs(3)).await;
            write_report!(true);
            break;
        }
        let remaining = deadline.saturating_duration_since(now);
        let wait_for = remaining.min(Duration::from_secs(5));
        match tokio::time::timeout(wait_for, socket.next()).await {
            Err(_) => {
                write_report!(false);
                continue;
            }
            Ok(None) => {
                errors.push("websocket closed".to_string());
                break;
            }
            Ok(Some(Err(e))) => {
                errors.push(format!("ws error: {e}"));
                break;
            }
            Ok(Some(Ok(msg))) => {
                let Message::Text(text) = msg else { continue };
                let Ok(value) = serde_json::from_str::<Value>(&text) else { continue };
                let kind = value.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "agent_call_started" => model_calls += 1,
                    "progress_tool_call" | "tool_call" => {
                        let name = value
                            .get("tool")
                            .or_else(|| value.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or("?")
                            .to_string();
                        *tool_calls.entry(name.clone()).or_insert(0) += 1;
                        if first_actions.len() < 12 {
                            first_actions.push(value);
                        }
                    }
                    "progress_tool_result" | "tool_result" => {
                        let name = value.get("tool").and_then(Value::as_str).unwrap_or("?").to_string();
                        let ok = value.get("success").and_then(Value::as_bool).unwrap_or(false);
                        if ok {
                            *tool_ok.entry(name).or_insert(0) += 1;
                        } else {
                            *tool_fail.entry(name).or_insert(0) += 1;
                        }
                    }
                    "tool_approval" => {
                        approvals += 1;
                        if let Some(id) = value.get("id").and_then(Value::as_str) {
                            let resp = json!({"type": "approval_response", "id": id, "allowed": true});
                            let _ = socket.send(Message::Text(resp.to_string())).await;
                        }
                    }
                    "progress_notice" => {
                        if let Some(content) = value.get("content").and_then(Value::as_str) {
                            if notices.len() < 200 {
                                notices.push(content.to_string());
                            }
                        }
                    }
                    "error" => {
                        if let Some(m) = value.get("message").and_then(Value::as_str) {
                            errors.push(m.to_string());
                        }
                    }
                    "message_complete" => {
                        completed = true;
                        answer = value.get("content").and_then(Value::as_str).unwrap_or("").to_string();
                        tokens_used = value.get("tokens_used").and_then(Value::as_u64).unwrap_or(0);
                        paused = value.get("paused").and_then(Value::as_bool).unwrap_or(false);
                        cancelled = value.get("cancelled").and_then(Value::as_bool).unwrap_or(false);
                        write_report!(true);
                        break;
                    }
                    _ => {}
                }
                if last_progress_write.elapsed() >= Duration::from_secs(5) {
                    last_progress_write = Instant::now();
                    write_report!(false);
                }
            }
        }
    }
    let _ = socket.close(None).await;
}

/// Copy-based verify: every original is still in place byte-for-byte, and the
/// output folder holds exactly one byte-identical copy of each file.
fn verify(manifest_path: &Path, dir: &Path, out: &Path, output_name: &str) {
    let manifest: Value = serde_json::from_slice(&std::fs::read(manifest_path).unwrap()).unwrap();
    let snap = snapshot(dir);
    let files_now = snap["files"].as_array().cloned().unwrap_or_default();
    let output_root = dir.join(output_name);
    let mut originals_intact = 0usize;
    let mut originals_missing: Vec<String> = Vec::new();
    let mut originals_changed: Vec<String> = Vec::new();
    let mut copies_found = 0usize;
    let mut copies_missing: Vec<String> = Vec::new();
    let mut copies_duplicated: Vec<String> = Vec::new();
    let mut copies_changed: Vec<String> = Vec::new();
    let mut copies_renamed = 0usize;
    let mut copies_by_folder: BTreeMap<String, usize> = BTreeMap::new();
    let mut sample_paths: Vec<String> = Vec::new();
    let total = manifest["files"].as_array().map(|a| a.len()).unwrap_or(0);

    for file in manifest["files"].as_array().unwrap() {
        let marker = file["marker"].as_str().unwrap();
        let rel = file["path"].as_str().unwrap();
        let original = dir.join(rel);
        let original_bytes = std::fs::read(&original).ok();
        let original_ok = match &original_bytes {
            Some(bytes) => {
                bytes.len() as u64 == file["bytes"].as_u64().unwrap_or(u64::MAX)
                    && file_markers(&original, bytes).iter().any(|m| m == marker)
            }
            None => false,
        };
        if original_ok {
            originals_intact += 1;
        } else if original.exists() {
            originals_changed.push(rel.to_string());
        } else {
            originals_missing.push(rel.to_string());
        }

        let candidates: Vec<&Value> = files_now
            .iter()
            .filter(|entry| {
                let path = entry["path"].as_str().unwrap_or("");
                let in_output = path.starts_with(&format!("{output_name}/"));
                in_output
                    && entry["markers"]
                        .as_array()
                        .map(|list| list.iter().any(|m| m.as_str() == Some(marker)))
                        .unwrap_or(false)
            })
            .collect();
        match candidates.len() {
            0 => copies_missing.push(marker.to_string()),
            1 => {
                let copy_rel = candidates[0]["path"].as_str().unwrap_or("");
                let copy_path = dir.join(copy_rel);
                let same = match (&original_bytes, std::fs::read(&copy_path).ok()) {
                    (Some(a), Some(b)) => a == &b,
                    _ => false,
                };
                if same {
                    copies_found += 1;
                    let original_name = Path::new(rel).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    let copy_name = Path::new(copy_rel).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    if copy_name != original_name {
                        copies_renamed += 1;
                    }
                    let inside = Path::new(copy_rel).strip_prefix(output_name).unwrap_or(Path::new(""));
                    let folder = inside
                        .parent()
                        .map(|p| {
                            let text = p.to_string_lossy().replace('\\', "/");
                            if text.is_empty() { ".".to_string() } else { text }
                        })
                        .unwrap_or_else(|| ".".to_string());
                    *copies_by_folder.entry(folder).or_insert(0) += 1;
                    if sample_paths.len() < 40 {
                        sample_paths.push(copy_rel.to_string());
                    }
                } else {
                    copies_changed.push(copy_rel.to_string());
                }
            }
            n => copies_duplicated.push(format!("{marker} x{n}")),
        }
    }

    let output_files = files_now
        .iter()
        .filter(|entry| entry["path"].as_str().map(|p| p.starts_with(&format!("{output_name}/"))).unwrap_or(false))
        .count();
    let extras_in_output = output_files.saturating_sub(copies_found);
    let ok = originals_missing.is_empty()
        && originals_changed.is_empty()
        && copies_missing.is_empty()
        && copies_duplicated.is_empty()
        && copies_changed.is_empty()
        && extras_in_output == 0
        && copies_found == total;
    let result = json!({
        "ok": ok,
        "original_count": manifest["count"],
        "originals_intact": originals_intact,
        "originals_missing": originals_missing,
        "originals_changed": originals_changed,
        "output_dir": output_name,
        "copies_found": copies_found,
        "copies_renamed": copies_renamed,
        "copies_kept_original_name": copies_found.saturating_sub(copies_renamed),
        "copies_missing": copies_missing,
        "copies_duplicated": copies_duplicated,
        "copies_content_mismatch": copies_changed,
        "copies_total_files_in_output": output_files,
        "extras_in_output": extras_in_output,
        "copies_by_folder": copies_by_folder,
        "total_files_now": snap["total_files"],
        "loose_files_in_root": snap["root_files"],
        "sample_after_paths": sample_paths,
    });
    std::fs::write(out, serde_json::to_vec_pretty(&result).unwrap()).unwrap();
    println!("{}", serde_json::to_string_pretty(&result).unwrap());
    let _ = output_root;
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("gen") => {
            let dir = PathBuf::from(&args[2]);
            let count: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(500);
            let m = generate(&dir, count).unwrap();
            println!("generated {} files in {}", m["count"], dir.display());
        }
        Some("run") => {
            run_ws(
                &args[2],
                &args[3],
                &args[4],
                Path::new(&args[5]),
                args[6].parse().unwrap_or(300),
                args.get(7).map(String::as_str) == Some("true"),
                args.get(8).map(String::as_str).unwrap_or("off"),
            )
            .await;
        }
        Some("snapshot") => {
            let snap = snapshot(Path::new(&args[2]));
            std::fs::write(&args[3], serde_json::to_vec_pretty(&snap).unwrap()).unwrap();
            println!("files={} root_files={}", snap["total_files"], snap["root_files"]);
        }
        Some("verify") => verify(
            Path::new(&args[2]),
            Path::new(&args[3]),
            Path::new(&args[4]),
            args.get(5).map(String::as_str).unwrap_or("organized"),
        ),
        _ => {
            eprintln!("usage: messy500 gen|run|snapshot|verify ...");
            std::process::exit(2);
        }
    }
}
