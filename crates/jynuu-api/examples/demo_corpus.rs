//! Video-demo corpus generator: every file has genuinely different content.
//!
//! Usage:
//!   demo_corpus gen <dir> <count>
//!
//! Unlike the messy500 generator, no two files share a body template verbatim:
//! each file belongs to one of twelve distinct named projects, has its own
//! subject, budget, dates, owners, metrics and reference code, and writes real
//! formats (docx/xlsx/pptx/pdf/png/wav/zip plus text formats). The generator
//! checks FNV-1a hashes and refuses to finish if any two files match.

use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 16
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        if hi <= lo { lo } else { lo + self.next() % (hi - lo + 1) }
    }
    fn pick<'a>(&mut self, items: &'a [&'static str]) -> &'static str {
        items[(self.next() as usize) % items.len()]
    }
}

struct Project {
    name: &'static str,
    subjects: &'static [&'static str],
    terms: &'static [&'static str],
}

const PROJECTS: &[Project] = &[
    Project {
        name: "Helios ERP",
        subjects: &[
            "General Ledger Migration", "Invoice Matching", "Tax Engine Rules", "Multi-Currency Settlement",
            "Accounts Receivable Aging", "Chart of Accounts Cleanup", "Payroll Cost Centres", "Procurement Workflow",
            "Period Close Automation", "Vendor Reconciliation",
        ],
        terms: &["ledger", "reconciliation", "posting", "fiscal period", "cost centre", "journal"],
    },
    Project {
        name: "Orion Banking",
        subjects: &[
            "Instant Payments API", "Fraud Scoring Model", "Biometric Login Flow", "Card Tokenisation",
            "Account Onboarding KYC", "Transaction Limits", "Cheque Imaging", "Currency Exchange Widget",
            "Statement Export", "Fraud Alert Tuning",
        ],
        terms: &["authorisation", "settlement", "token", "KYC check", "transaction", "issuer"],
    },
    Project {
        name: "Atlas Logistics",
        subjects: &[
            "Warehouse Slotting", "Fleet Route Optimisation", "Cold Chain Telemetry", "Cross-Dock Scheduling",
            "Barcode Scanner Rollout", "Last-Mile Delivery", "Customs Manifest Sync", "Pallet Tracking",
            "Carrier Rate Card", "Returns Handling",
        ],
        terms: &["shipment", "pallet", "dock bay", "carrier", "consignment", "manifest"],
    },
    Project {
        name: "Nimbus Cloud",
        subjects: &[
            "Kubernetes Cluster Autoscaling", "Object Storage Tiering", "Private DNS Cutover", "Load Balancer Migration",
            "GPU Node Pool", "Secrets Manager Rotation", "Disaster Recovery Drill", "Ingress Controller Upgrade",
            "Observability Stack", "Spot Instance Policy",
        ],
        terms: &["cluster", "pod", "bucket", "ingress", "failover", "replica"],
    },
    Project {
        name: "Vega Retail",
        subjects: &[
            "Checkout Redesign", "Product Search Relevance", "Loyalty Points Engine", "Cart Abandonment Funnel",
            "Store Inventory Sync", "Mobile Wallet Checkout", "Gift Card Integration", "Seasonal Catalogue",
            "Personalised Recommendations", "Returns Portal",
        ],
        terms: &["storefront", "basket", "SKU", "conversion", "voucher", "checkout"],
    },
    Project {
        name: "Titan Manufacturing",
        subjects: &[
            "Predictive Maintenance Sensors", "Robotic Arm Calibration", "OEE Dashboard", "Quality Control Vision",
            "CNC Tool Life Tracking", "Line Changeover Procedure", "Energy Consumption Audit", "Supplier Defect Rate",
            "Safety Interlock Review", "Batch Traceability",
        ],
        terms: &["actuator", "cycle time", "tolerance", "scrap rate", "conveyor", "torque"],
    },
    Project {
        name: "Lyra Healthcare",
        subjects: &[
            "Patient Portal Redesign", "Appointment Reminders", "HL7 Interface Upgrade", "Prescription Refill Flow",
            "Clinic Capacity Planning", "Medical Imaging Archive", "Consent Form Digitisation", "Triage Queue Rules",
            "Lab Result Delivery", "Discharge Summary Template",
        ],
        terms: &["clinic", "patient", "lab result", "ward", "referral", "diagnostic"],
    },
    Project {
        name: "Zephyr Energy",
        subjects: &[
            "Solar Inverter Telemetry", "Wind Turbine Predictive Models", "Battery Storage Dispatch", "Grid Load Forecasting",
            "Substation Sensor Mesh", "Smart Meter Data Pipeline", "Peak Shaving Strategy", "Carbon Credit Ledger",
            "Fault Isolation Alerts", "Renewable Portfolio Yield",
        ],
        terms: &["megawatt", "inverter", "turbine", "substation", "kilowatt-hour", "curtailment"],
    },
    Project {
        name: "Aurora Education",
        subjects: &[
            "Adaptive Quiz Engine", "Video Lecture Streaming", "Certificate Verification", "Instructor Dashboard",
            "Course Catalogue Search", "Cohort Analytics", "Accessibility Captioning", "Offline Lesson Sync",
            "Assignment Plagiarism Check", "Student Progress Report",
        ],
        terms: &["curriculum", "assessment", "rubric", "lesson", "enrolment", "syllabus"],
    },
    Project {
        name: "Pegasus Security",
        subjects: &[
            "Zero Trust Network Policy", "Endpoint Detection Rollout", "Phishing Simulation Campaign", "Privileged Access Vault",
            "Certificate Lifecycle Audit", "SIEM Rule Tuning", "Penetration Test Remediation", "Identity Federation",
            "Ransomware Tabletop", "API Key Rotation",
        ],
        terms: &["firewall", "privilege", "token scope", "vulnerability", "threat", "sandbox"],
    },
    Project {
        name: "Solstice Marketing",
        subjects: &[
            "Spring Product Launch", "Influencer Partnership Programme", "Email Nurture Sequence", "Brand Identity Refresh",
            "Trade Show Booth", "Paid Search Budget Split", "Customer Loyalty Event", "Video Ad Storyboard",
            "Regional Press Release", "Webinar Registration Drive",
        ],
        terms: &["campaign", "audience", "impressions", "creative", "channel", "lead"],
    },
    Project {
        name: "Quantum Analytics",
        subjects: &[
            "Customer Data Platform Ingest", "Churn Prediction Pipeline", "Real-Time Event Streaming", "Feature Store Design",
            "Cohort Retention Model", "Data Warehouse Partitioning", "Anomaly Detection Alerts", "Semantic Layer Metrics",
            "Notebook Governance", "Data Lineage Catalogue",
        ],
        terms: &["feature", "dataset", "pipeline", "aggregation", "schema", "model drift"],
    },
];

const TOPICS: &[&str] = &[
    "Budget Review", "Rollout Plan", "Risk Register", "Incident Postmortem", "Design Specification",
    "KPI Summary", "Procurement Quote", "Test Strategy", "Migration Runbook", "Executive Brief",
    "Compliance Audit", "Capacity Forecast", "Vendor Evaluation", "Weekly Status Notes", "Architecture Decision",
];

const FIRST_NAMES: &[&str] = &[
    "Amara", "Liam", "Priya", "Mateo", "Sofia", "Noah", "Ingrid", "Kenji", "Clara", "Omar",
    "Elena", "Tariq", "Hannah", "Diego", "Nadia", "Felix", "Mira", "Jonas", "Aisha", "Viktor",
];
const LAST_NAMES: &[&str] = &[
    "Okafor", "Lindqvist", "Nair", "Herrera", "Moreau", "Kim", "Novak", "Sato", "Fischer", "Haddad",
    "Petrova", "Mansour", "Berg", "Silva", "Khan", "Weber", "Costa", "Larsen", "Ali", "Kovacs",
];
const CITIES: &[&str] = &[
    "Rotterdam", "Singapore", "Manchester", "Toronto", "Lisbon", "Helsinki", "Zurich", "Dublin",
    "Munich", "Oslo", "Barcelona", "Vienna", "Melbourne", "Stockholm", "Warsaw", "Prague",
];
const VENDORS: &[&str] = &[
    "Baltic Systems", "Cedarpoint Labs", "Northgate Industrial", "Solmira Consulting", "Kestrel Networks",
    "Vireo Software", "Bluecrest Analytics", "Tundra Components", "Alderwood Logistics", "Mistral Cloud",
];
const STATUSES: &[&str] = &["approved", "in review", "on hold", "pilot", "rolled out", "draft"];
const MONTHS: &[&str] = &[
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
];

fn other(message: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Other, message.into())
}

struct Fact {
    project: &'static str,
    ref_code: String,
    title: String,
    topic: &'static str,
    subject: String,
    year: u64,
    month: &'static str,
    owner: String,
    approver: String,
    city: &'static str,
    vendor: &'static str,
    budget: u64,
    variance_pct: i64,
    headcount: u64,
    metric_a: f64,
    metric_b: f64,
    metric_c: u64,
    status: &'static str,
    terms: Vec<&'static str>,
    sentences: Vec<String>,
}

fn make_fact(rng: &mut Lcg, index: usize) -> Fact {
    let project = &PROJECTS[(index * 5 + (rng.next() as usize) % 3) % PROJECTS.len()];
    let subject = project.subjects[rng.range(0, project.subjects.len() as u64 - 1) as usize];
    let topic = TOPICS[rng.range(0, TOPICS.len() as u64 - 1) as usize];
    let year = rng.range(2022, 2026);
    let month = MONTHS[rng.range(0, 11) as usize];
    let first = rng.pick(FIRST_NAMES);
    let last = rng.pick(LAST_NAMES);
    let owner = format!("{first} {last}");
    let approver = format!("{} {}", rng.pick(FIRST_NAMES), rng.pick(LAST_NAMES));
    let city = rng.pick(CITIES);
    let vendor = rng.pick(VENDORS);
    let budget = rng.range(12, 950) * 1000 + rng.range(1, 99) * 10;
    let variance_pct = rng.range(0, 52) as i64 - 18;
    let headcount = rng.range(3, 64);
    let metric_a = rng.range(40, 995) as f64 / 10.0;
    let metric_b = rng.range(101, 9995) as f64 / 100.0;
    let metric_c = rng.range(2_000, 980_000);
    let status = rng.pick(STATUSES);
    let term1 = project.terms[rng.range(0, project.terms.len() as u64 - 1) as usize];
    let term2 = project.terms[rng.range(0, project.terms.len() as u64 - 1) as usize];
    let ref_code = format!("REF-{:05}-{:05X}", index + 1, rng.range(0x1000, 0xFFFF));
    let title = format!("{} {} {}", project.name, subject, topic);

    let sentences = vec![
        format!(
            "{} is preparing the {} for {subject} under the {} programme, coordinated by {} from the {} office.",
            project.name, topic, project.name, owner, city
        ),
        format!(
            "The approved envelope for {} is ${budget}, a variance of {variance_pct}% against the {year} forecast signed off by {approver} in {month} {year}.",
            subject
        ),
        format!(
            "Delivery involves {headcount} engineers and operations staff working with {vendor} on {term1} and {term2} dependencies."
        ),
        format!(
            "During the {month} pilot the {term1} benchmark measured {metric_a:.1} throughput units per minute and {metric_b:.2}% error-free runs across {metric_c} records."
        ),
        format!(
            "Status on {} is currently {status}; the next milestone for {subject} is scheduled in {} {}, reference {ref_code}.",
            topic,
            MONTHS[rng.range(0, 11) as usize],
            rng.range(2025, 2027)
        ),
        format!(
            "Open actions: audit {term2} handoffs before {month} {}, reconcile {vendor} invoices against ${} reserved, and confirm {ref_code} with {} ({approver}).",
            year,
            budget / 3 + index as u64,
            rng.pick(FIRST_NAMES)
        ),
    ];

    Fact {
        project: project.name,
        ref_code,
        title,
        topic,
        subject: subject.to_string(),
        year,
        month,
        owner,
        approver,
        city,
        vendor,
        budget,
        variance_pct,
        headcount,
        metric_a,
        metric_b,
        metric_c,
        status,
        terms: vec![term1, term2],
        sentences,
    }
}

fn write_body(path: &Path, ext: &str, fact: &Fact) -> std::io::Result<()> {
    let project = fact.project;
    let title = fact.title.as_str();
    let s = &fact.sentences;
    match ext {
        "docx" => {
            let blocks = vec![
                json!({"kind": "heading", "text": title}),
                json!({"kind": "paragraph", "text": format!("Project: {project} | Reference: {}", fact.ref_code)}),
            ];
            let mut all = blocks;
            for para in s {
                all.push(json!({"kind": "paragraph", "text": para}));
            }
            let doc = jynuu_office::document::parse(&json!({
                "title": title,
                "doc_type": "report",
                "blocks": all,
            }))
            .map_err(|e| other(e.to_string()))?;
            jynuu_office::document::write(&doc, path).map(|_| ()).map_err(other)
        }
        "xlsx" => {
            let mut rows = Vec::new();
            for (i, para) in s.iter().enumerate() {
                rows.push(json!([
                    format!("{} line {}: {}", fact.terms[i % 2], i + 1, para.chars().take(70).collect::<String>()),
                    fact.budget + i as u64 * 1375 - 4200,
                    format!("{}-{}", fact.ref_code, i + 1),
                    format!("{} {} {}", fact.month, fact.year, i)
                ]));
            }
            let book = jynuu_office::workbook::parse(&json!({
                "title": title,
                "workbook_type": "budget",
                "currency": "$",
                "sheets": [{
                    "name": "Plan",
                    "columns": ["Workstream", "Budget USD", "Owner Ref", "Milestone"],
                    "rows": rows
                }]
            }))
            .map_err(|e| other(e.to_string()))?;
            jynuu_office::workbook::write(&book, path).map(|_| ()).map_err(other)
        }
        "pptx" => {
            let slides = vec![
                json!({"layout": "bullets", "title": s[0].chars().take(90).collect::<String>(), "bullets": [&s[1], &s[2]]}),
                json!({"layout": "bullets", "title": format!("{} metrics in {}", fact.terms[0], fact.month), "bullets": [&s[3], &s[4]]}),
                json!({"layout": "bullets", "title": format!("Risks and owners for {}", fact.vendor), "bullets": [&s[5], &s[1]]}),
            ];
            let deck = jynuu_office::deck::parse(&json!({
                "title": title,
                "subtitle": format!("{project} — presented in {} by {}", fact.city, fact.owner),
                "slides": slides
            }))
            .map_err(|e| other(e.to_string()))?;
            jynuu_office::deck::write(&deck, path).map(|_| ()).map_err(other)
        }
        "pdf" => {
            let mut blocks = vec![
                jynuu_office::pdf::PdfBlock::Heading(1, title.to_string()),
                jynuu_office::pdf::PdfBlock::Para(format!("Project: {project} - Reference: {}", fact.ref_code)),
            ];
            for para in s {
                blocks.push(jynuu_office::pdf::PdfBlock::Para(para.clone()));
            }
            jynuu_office::pdf::export_blocks(&blocks, title, "a4", path).map(|_| ()).map_err(other)
        }
        "md" => {
            let mut out = format!("# {title}\n\nProject: **{project}**  \nReference: `{}`\n\n", fact.ref_code);
            for para in s {
                out.push_str(&format!("- {para}\n"));
            }
            std::fs::write(path, out)
        }
        "txt" => {
            let mut out = format!("{title}\nProject: {project} | Owner: {} | Ref: {}\n\n", fact.owner, fact.ref_code);
            out.push_str(&s.join("\n\n"));
            out.push('\n');
            std::fs::write(path, out)
        }
        "csv" => {
            let mut out = format!("ref,project,topic,item,budget_usd,owner,vendor,metric_pct,status\n");
            for (i, para) in s.iter().enumerate() {
                out.push_str(&format!(
                    "{}-{},\"{}\",\"{}\",workstream {}, {},\"{}\",\"{}\",{}, {}\n",
                    fact.ref_code, i + 1, project, fact.topic, i + 1,
                    fact.budget + i as u64 * 911, fact.owner, fact.vendor,
                    fact.metric_a + i as f64 * 0.7, fact.status
                ));
                if i == 0 {
                    out.push_str(&format!("# {}\n", para.replace('\n', " ")));
                }
            }
            std::fs::write(path, out)
        }
        "html" => {
            let lis: String = s.iter().map(|line| format!("<li>{line}</li>\n")).collect();
            std::fs::write(path, format!(
                "<!doctype html>\n<html><head><meta charset=\"utf-8\"><title>{title}</title></head>\n<body>\n<h1>{title}</h1>\n<p>Project: {project} &middot; Reference: {} &middot; Site: {}</p>\n<ul>\n{lis}</ul>\n</body></html>\n",
                fact.ref_code, fact.city
            ))
        }
        "json" => {
            let tasks: Vec<Value> = s.iter().enumerate().map(|(i, line)| json!({
                "id": format!("{}-T{i}", fact.ref_code),
                "detail": line,
                "budget_usd": fact.budget + i as u64 * 777,
                "state": if i % 2 == 0 { fact.status } else { "scheduled" },
            })).collect();
            std::fs::write(path, serde_json::to_vec_pretty(&json!({
                "project": project,
                "title": title,
                "reference": fact.ref_code,
                "fiscal_year": fact.year,
                "budget_usd": fact.budget,
                "tasks": tasks,
            })).unwrap())
        }
        "toml" => {
            let mut items = String::new();
            for (i, line) in s.iter().enumerate() {
                items.push_str(&format!("[[item]]\ncode = \"{}-{}\"\nnote = \"{}\"\nvalue = {}\n\n", fact.ref_code, i, line.replace('"', "'"), fact.budget - i as u64 * 1234));
            }
            std::fs::write(path, format!("title = \"{title}\"\nproject = \"{project}\"\nowner = \"{}\"\n\n{items}", fact.owner))
        }
        "rs" => {
            let mut body = String::new();
            for (i, line) in s.iter().enumerate() {
                body.push_str(&format!("/// {}\npub const NOTE_{i}: &str = \"{}\";\n", line.replace('"', "'"), line.replace('"', "'")));
            }
            std::fs::write(path, format!(
                "// {title}\n// Project: {project}, ref {}\npub fn project_name() -> &'static str {{ \"{project}\" }}\n{body}",
                fact.ref_code
            ))
        }
        "py" => {
            let mut body = String::new();
            for (i, line) in s.iter().enumerate() {
                body.push_str(&format!("# {}\nTASK_{i} = {}\n", line, 1000 + fact.budget % 9000 + i as u64 * 37));
            }
            std::fs::write(path, format!(
                "\"\"\"{title}\"\"\"\nPROJECT = \"{project}\"\nREFERENCE = \"{}\"\n{b}",
                fact.ref_code, b = body
            ))
        }
        "sql" => {
            let mut body = String::new();
            for (i, line) in s.iter().enumerate() {
                body.push_str(&format!("-- {}\nINSERT INTO plans (ref, item_no, amount) VALUES ('{}', {}, {});\n", line.replace('\'', "''"), fact.ref_code, i + 1, fact.budget - i as u64 * 530));
            }
            std::fs::write(path, format!("-- {title}\n-- project: {project}\n{body}"))
        }
        "png" => write_png(path, fact),
        "svg" => {
            let (r, g, b) = (fact.budget % 220 + 20, (fact.metric_a as u64) % 200 + 30, (fact.headcount * 4) % 220 + 25);
            let subj = &fact.subject;
            let snippet: String = s[1].chars().take(58).collect();
            std::fs::write(path, format!(
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"640\" height=\"360\" viewBox=\"0 0 640 360\">\n<title>{title}</title>\n<rect width=\"640\" height=\"360\" fill=\"#eef2f8\"/>\n<rect x=\"28\" y=\"28\" width=\"584\" height=\"90\" rx=\"14\" fill=\"rgb({r},{g},{b})\"/>\n<text x=\"48\" y=\"72\" font-family=\"sans-serif\" font-size=\"24\" fill=\"white\">{project}</text>\n<text x=\"48\" y=\"105\" font-family=\"sans-serif\" font-size=\"16\" fill=\"white\">{subj} — {}</text>\n<text x=\"32\" y=\"165\" font-family=\"monospace\" font-size=\"14\" fill=\"#223\">{snippet}</text>\n<text x=\"32\" y=\"200\" font-family=\"monospace\" font-size=\"14\" fill=\"#223\">Budget: ${} | Owner: {} | Year: {}</text>\n<text x=\"32\" y=\"235\" font-family=\"monospace\" font-size=\"14\" fill=\"#223\">Status: {} | Vendor: {}</text>\n<text x=\"32\" y=\"285\" font-family=\"monospace\" font-size=\"13\" fill=\"#445\">Metrics: {:.1} throughput, {:.2}% clean runs</text>\n<text x=\"32\" y=\"315\" font-family=\"monospace\" font-size=\"13\" fill=\"#667\">Ref: {} (generated for {})</text>\n</svg>\n",
                fact.topic, fact.budget, fact.owner, fact.year, fact.status, fact.vendor, fact.metric_a, fact.metric_b, fact.ref_code, fact.city
            ))
        }
        "wav" => write_wav(path, fact, &mut rng_from_fact(fact)),
        "zip" => write_zip(path, fact),
        _ => std::fs::write(path, s.join("\n")),
    }
}

fn rng_from_fact(fact: &Fact) -> Lcg {
    Lcg(fact.budget.wrapping_mul(31).wrapping_add(fact.ref_code.len() as u64 * 7919) ^ (fact.year << 32))
}

fn write_png(path: &Path, fact: &Fact) -> std::io::Result<()> {
    let width: u32 = 360;
    let height: u32 = 240;
    let mut data = Vec::with_capacity((width * height * 3) as usize);
    let h = fnv1a(fact.ref_code.as_bytes());
    let seed: u32 = (h % 65536) as u32;
    let tint: u32 = ((h >> 16) % 200) as u32;
    for y in 0..height {
        for x in 0..width {
            let bar: u32 = (x / 18) % (fact.sentences.len() as u32);
            let band_h: u32 = 20 + ((seed + bar * (23 + (tint % 19))) % 170);
            let in_bar = y > height - 20 - band_h && x % 18 != 0;
            let (r, g, b): (u32, u32, u32) = if in_bar {
                ((seed + bar * 37 + tint) % 200 + 40, (x + seed + tint * 3) % 255, (y + bar * 17 + tint * 5) % 255)
            } else {
                ((x + y) % 40 + 215, (x + y / 2) % 20 + 230, 250)
            };
            data.extend_from_slice(&[r.min(255) as u8, g.min(255) as u8, b.min(255) as u8]);
        }
    }
    let file = std::fs::File::create(path)?;
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| other(format!("{e}")))?;
    writer.write_image_data(&data).map_err(|e| other(format!("{e}")))
}

fn write_wav(path: &Path, fact: &Fact, rng: &mut Lcg) -> std::io::Result<()> {
    let sample_rate: u32 = 16_000;
    let tones = 10 + (fact.budget % 14) as usize;
    let samples_per_tone = 1_600u32;
    let mut samples: Vec<i16> = Vec::with_capacity(tones * samples_per_tone as usize);
    let base_freq = 220.0 + (fact.metric_a as f64);
    for _t in 0..tones {
        let freq = base_freq * (1.0 + (rng.range(1, 18) as f64) / 24.0);
        for n in 0..samples_per_tone {
            let tt = n as f64 / sample_rate as f64;
            let envelope = if n < 200 { n as f64 / 200.0 } else { 1.0 };
            let value = (2.0 * std::f64::consts::PI * freq * tt).sin() * 12_000.0 * envelope;
            samples.push(value as i16);
        }
    }
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        pcm.extend_from_slice(&sample.to_le_bytes());
    }
    let data_len = pcm.len() as u32;
    let mut out = Vec::with_capacity(44 + pcm.len() + 64);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&pcm);
    // Trailing annotation chunk (RIFF allows non-audio metadata chunks).
    let note = format!("{project} | {title} | {ref_code} | {owner}\0", project = fact.project, title = fact.title, ref_code = fact.ref_code, owner = fact.owner);
    let padded = if note.len() % 2 == 1 { note.len() + 1 } else { note.len() };
    out.extend_from_slice(b"NOTE");
    out.extend_from_slice(&(padded as u32).to_le_bytes());
    out.extend_from_slice(note.as_bytes());
    while out.len() % 2 != 0 { out.push(0); }
    std::fs::write(path, out)
}

fn write_zip(path: &Path, fact: &Fact) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut zip = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    zip.start_file(format!("{}_brief.txt", fact.ref_code), options).map_err(|e| other(e.to_string()))?;
    zip.write_all(format!("{}\n\n{}\n\nReference: {}\n", fact.title, fact.sentences.join("\n\n"), fact.ref_code).as_bytes())?;
    zip.start_file(format!("{}_metrics.csv", fact.ref_code), options).map_err(|e| other(e.to_string()))?;
    let mut csv = String::from("metric,value,owner\n");
    for (i, _line) in fact.sentences.iter().enumerate() {
        csv.push_str(&format!("\"line {}\",{},\"{}\"\n", i + 1, fact.metric_b + i as f64, fact.owner));
    }
    zip.write_all(csv.as_bytes())?;
    zip.finish().map_err(|e| other(e.to_string()))?;
    Ok(())
}

fn messy_name(rng: &mut Lcg, index: usize, ext: &str) -> String {
    const WORDS: &[&str] = &[
        "doc", "scan", "export", "draft", "final", "copy", "notes", "data", "table", "deck",
        "brief", "file", "new", "v2", "version", "misc", "print", "share", "tmp", "latest",
        "untitled", "download", "export_final", "use_this", "approved", "revised",
    ];
    let w1 = rng.pick(WORDS);
    let w2 = rng.pick(WORDS);
    let sep = [" ", "_", "-", "  ", "__", ". "][rng.range(0, 5) as usize];
    let n = rng.range(10, 9999);
    let stem = match rng.range(0, 8) {
        0 => format!("{w1}{sep}{w2} FINAL FINAL v{}", rng.range(1, 9)),
        1 => format!("{w1} ({}, copy)", rng.range(1, 99)),
        2 => format!("IMG_{}02{:02}_{:04}", rng.range(0, 20), rng.range(1, 28), n),
        3 => format!("Screenshot 202{}-{:02}-{:02} at {}.{}.{}", rng.range(3, 6), rng.range(1, 12), rng.range(1, 28), rng.range(10, 22), rng.range(10, 59), rng.range(10, 59)),
        4 => format!("DL-{:07}", 10_000_000 + rng.range(0, 89_000_000)),
        5 => format!("untitled ({})({})", rng.range(1, 40), rng.range(1, 10)),
        6 => format!("{}---{}---old copy---v{}", w1.to_uppercase(), w2.to_uppercase(), rng.range(0, 5)),
        7 => format!("{}.asdf.qwerty.{}", w1, index % 23),
        _ => format!("{} {} {}", w1, w2, rng.pick(&["final", "new", "real", "latest", "use this", "v3"])),
    };
    let stem = format!("{stem}_{index:04}");
    format!("{stem}{ext}")
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn generate(root: &Path, count: usize) -> std::io::Result<Value> {
    if root.exists() {
        let non_empty = std::fs::read_dir(root)?.next().transpose()?.is_some();
        if non_empty {
            return Err(other(format!("{} is not empty; choose a fresh folder", root.display())));
        }
    }
    std::fs::create_dir_all(root)?;
    let exts = [
        ".pdf", ".docx", ".xlsx", ".pptx", ".md", ".txt", ".csv", ".html", ".json", ".toml",
        ".rs", ".py", ".sql", ".png", ".svg", ".wav", ".zip",
    ];
    let mut rng = Lcg(0xdead_beef_2026_12);
    let mut used_names: HashSet<String> = HashSet::new();
    let mut used_hashes: HashMap<u64, usize> = HashMap::new();
    let mut used_refs: HashSet<String> = HashSet::new();
    let mut project_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut entries = Vec::new();

    for index in 0..count {
        let ext = exts[(index * 7 + (rng.next() as usize) % exts.len()) % exts.len()];
        let mut name = messy_name(&mut rng, index, ext);
        while !used_names.insert(name.to_ascii_lowercase()) {
            name = format!("copy_{name}");
        }
        let fact = make_fact(&mut rng, index);
        if !used_refs.insert(fact.ref_code.clone()) {
            return Err(other(format!("duplicate reference {}", fact.ref_code)));
        }
        let path = root.join(&name);
        write_body(&path, ext.trim_start_matches('.'), &fact)?;
        let bytes = std::fs::read(&path)?;
        let hash = fnv1a(&bytes);
        if let Some(prev) = used_hashes.insert(hash, index) {
            return Err(other(format!("duplicate file content between {prev} and {index} ({name})")));
        }
        *project_counts.entry(fact.project).or_insert(0) += 1;
        entries.push(json!({
            "path": name,
            "bytes": bytes.len(),
            "fnv1a": format!("{hash:016x}"),
            "ref": fact.ref_code,
            "title": fact.title,
            "project": fact.project,
        }));
    }

    let manifest = json!({
        "root": root.display().to_string(),
        "count": count,
        "unique_contents": used_hashes.len(),
        "projects": project_counts,
        "files": entries,
    });
    std::fs::write(
        root.with_extension("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )?;
    Ok(manifest)
}

/// Check a post-organize output directory against the manifest: every
/// original is untouched and every file content appears exactly once.
fn verify(manifest_path: &Path, originals: &Path, copies_dir: &Path) -> std::io::Result<Value> {
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(manifest_path)?)?;
    let files = manifest["files"].as_array().ok_or_else(|| other("manifest has no files"))?;
    let mut expected: HashMap<String, String> = HashMap::new();
    for entry in files {
        let name = entry["path"].as_str().unwrap_or_default().to_string();
        let bytes = std::fs::read(originals.join(&name))?;
        let hash = format!("{:016x}", fnv1a(&bytes));
        if entry["fnv1a"].as_str() != Some(hash.as_str()) {
            return Err(other(format!("original {name} was modified")));
        }
        expected.insert(hash, entry["ref"].as_str().unwrap_or_default().to_string());
    }

    let mut found_hashes: HashMap<String, Vec<String>> = HashMap::new();
    let mut total_copies = 0usize;
    let mut stack = vec![copies_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for item in std::fs::read_dir(&dir)? {
            let item = item?;
            let path = item.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                total_copies += 1;
                let mut bytes = Vec::new();
                std::fs::File::open(&path)?.read_to_end(&mut bytes)?;
                let hash = format!("{:016x}", fnv1a(&bytes));
                let rel = path.strip_prefix(copies_dir).unwrap_or(&path).to_string_lossy().replace('\\', "/");
                found_hashes.entry(hash).or_default().push(rel);
            }
        }
    }

    let unique_hashes = found_hashes.keys().len();
    let all_matched = expected.len() == found_hashes.len()
        && expected.keys().all(|h| found_hashes.get(h).map(|v| v.len() == 1).unwrap_or(false));
    let all_unique = found_hashes.values().all(|paths| paths.len() == 1);

    let mut top: BTreeMap<String, usize> = BTreeMap::new();
    let mut proj_names: BTreeMap<String, usize> = BTreeMap::new();
    for hash_paths in found_hashes.values() {
        for rel in hash_paths {
            let head = rel.split('/').next().unwrap_or("").to_string();
            *top.entry(head).or_insert(0) += 1;
            let parts: Vec<&str> = rel.split('/').collect();
            if parts.first() == Some(&"Projects") && parts.len() > 2 {
                *proj_names.entry(parts[1].to_string()).or_insert(0) += 1;
            }
        }
    }

    Ok(json!({
        "originals_untouched": expected.len(),
        "copies_total": total_copies,
        "copies_unique_contents": unique_hashes,
        "all_expected_contents_copied_once": all_matched && all_unique,
        "by_top_folder": top,
        "projects": proj_names,
    }))
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("gen") => {
            let root = PathBuf::from(&args[2]);
            let count: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(500);
            let manifest = generate(&root, count)?;
            let top = manifest["projects"].clone();
            println!("generated {} files in {} — all unique contents", count, root.display());
            println!("by project: {top}");
        }
        Some("verify") => {
            let report = verify(
                Path::new(&args[2]),
                Path::new(&args[3]),
                Path::new(&args[4]),
            )?;
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
            if report["all_expected_contents_copied_once"] != json!(true) {
                std::process::exit(2);
            }
        }
        _ => {
            eprintln!("usage: demo_corpus gen <dir> <count> | verify <manifest> <originals_dir> <copies_dir>");
            std::process::exit(1);
        }
    }
    Ok(())
}
