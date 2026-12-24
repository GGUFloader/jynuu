//! Making Office files, in Rust, with no third-party document library.
//!
//! The Python app's `core/presentations/`, `core/word/`, `core/sheet/` and
//! `core/pdf/` are the documents-first half of that build: a `.pptx`, a `.docx`
//! and an `.xlsx` are plain writes rather than scripts to approve, because a
//! machine with this app and nothing else has to be able to make one.
//!
//! Each format is two halves:
//!
//! * a **spec** - the forgiving half. A model's outline becomes something that
//!   can be drawn: an unknown layout becomes bullets, a ragged table is padded,
//!   a deck with no cover gets one, and everything that could not be honoured is
//!   reported rather than silently dropped.
//! * a **writer** - the strict half. It emits OOXML and then validates the
//!   package the way a viewer does (`ooxml::problems`), because a file that
//!   opens with a repair prompt reads as a broken feature rather than an error
//!   message.

pub mod deck;
pub mod deck_read;
pub mod docx_edit;
pub mod docx_read;
pub mod document;
pub mod ooxml;
pub mod pdf;
pub mod peek;
pub mod props;
pub mod text;
pub mod workbook;
pub mod workbook_read;

pub use deck::{Deck, Layout, Palette};
pub use document::{Block, Doc, Kind};
pub use ooxml::problems;
pub use workbook::{Book, NumFmt, Sheet};

/// The document types a writer knows, from one list. The planner's prompt, the
/// composer's menu and the tool's description all read this, so a type cannot
/// be offered in one place and refused in another.
pub const DECK_TYPES: &[(&str, &str)] = &[
    ("pitch", "Winning over an audience: problem, why now, solution, traction, the ask."),
    ("report", "Telling an audience what happened and what it means."),
    ("lesson", "Teaching a procedure: context, steps, practice, recap."),
    ("update", "A short status: where we are, what changed, what is next."),
    ("review", "What was learned, what was decided, what follows."),
];

pub const DOC_TYPES: &[(&str, &str)] = &[
    ("memo", "A decision and its reasons, short, for people who already have context."),
    ("report", "Findings and what they mean, with sections and a recommendation."),
    ("proposal", "A problem, a plan, the cost, and why it is worth it."),
    ("spec", "What will be built, for whom, and how it will be judged."),
    ("guide", "A procedure someone follows without you beside them."),
    ("letter", "One reader, one matter, no headings."),
];

pub const WORKBOOK_TYPES: &[(&str, &str)] = &[
    ("budget", "Planned against actual, with the variance as a rule."),
    ("expense", "Dated amounts, a category, and what was left over."),
    ("forecast", "Months across, assumptions in their own column."),
    ("ledger", "One row per entry, a running balance."),
    ("invoice", "What is owed, for whom, against what."),
    ("tracker", "One row per thing being followed, one column for its state."),
];

/// The craft advice that travels with a tool description. It is a tool addon
/// because the one text a local model definitely reads is the tool's own
/// description, and a slide of prose is the failure this prevents.
pub fn deck_addon() -> &'static str {
    "\nA slide holds a handful of short lines - 3 to 5 bullets of at most 12 words each - \
     and the rest belongs in 'notes', which is what you would say out loud. \
     Write the slide's title as the claim, not the topic: \"Churn doubled after the pricing change\" \
     is a title; \"Churn\" is a label. Put the deck's role on each slide in 'kicker' \
     (PROBLEM, WHY NOW, TRACTION, THE ASK) so the arc is visible."
}

pub fn document_addon() -> &'static str {
    "\nA document opens with the answer, not the background: the first section says what the reader \
     should do or know, and the rest supports it. Give every section a heading. \
     A comparison belongs in a table, a definition the reader must not miss belongs in a callout, \
     and prose belongs in paragraphs of full sentences - the paragraphs are the document. \
     Do not write one wall of text, and do not number a list that is really prose."
}

pub fn workbook_addon() -> &'static str {
    "\nRow 1 is the header row; do not write a title row above it, because the formulas address \
     rows by number. Name the columns after what they mean (Item, Budget, Actual, Variance) and \
     give each a format. A computed column is one 'formula' template with {r} for the row - \
     do not type the same rule into every row. Set 'total': true when the numbers should add up. \
     A chart is one 'chart' on the sheet: a 'kind' (bar, line or pie), a 'title', and 'series' \
     naming the columns to plot - the first column supplies the labels, so a chart of a \
     two-column sheet plots the second column against the first."
}

/// The coherent half: what a writer emits, its own reader must take back. This
/// is the rule the four defects found by opening files in Word all broke, so it
/// is stated once instead of as four separate regressions.
#[cfg(test)]
mod round_trip {
    use crate::document::{Block, Doc, Kind};
    use crate::{document, docx_read};

    fn scratch(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-round-trip-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        root.join(name)
    }

    fn part(path: &std::path::Path, name: &str) -> String {
        use std::io::Read;
        let file = std::fs::File::open(path).unwrap();
        let mut archive = zip::ZipArchive::new(file).unwrap();
        let mut text = String::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_string(&mut text)
            .unwrap();
        text
    }

    fn every_shape() -> Doc {
        let mut caption = Block::table(
            vec!["Item".to_string(), "Cost".to_string()],
            vec![
                vec!["Paper".to_string(), "12".to_string()],
                vec!["Ink".to_string(), "30".to_string()],
            ],
        );
        caption.caption = "Figures".to_string();
        let mut quote = Block {
            kind: Kind::Quote,
            text: "Keep it local.".to_string(),
            level: 0,
            items: Vec::new(),
            headers: Vec::new(),
            rows: Vec::new(),
            caption: String::new(),
            attribution: "The team".to_string(),
            width: 100,
        };
        quote.level = 0;
        Doc {
            title: "Quarterly plan".to_string(),
            subtitle: "Draft for review".to_string(),
            author: String::new(),
            date: String::new(),
            blocks: vec![
                Block::heading(1, "Scope"),
                Block::paragraph("We ship in November."),
                Block::heading(2, "What is in scope"),
                Block::bullets(vec!["One thing".to_string(), "Another".to_string()]),
                Block::numbers(vec!["First".to_string(), "Second".to_string()]),
                quote,
                Block::callout("Note", "No network is used."),
                caption,
                Block { kind: Kind::PageBreak, ..Block::paragraph("") },
                Block::heading(3, "Out of scope"),
                Block::paragraph("Everything else."),
            ],
            cover: true,
            contents: true,
            numbered_headings: false,
            page: "a4".to_string(),
            footer: String::new(),
            warnings: Vec::new(),
        }
    }

    #[test]
    fn a_written_date_is_a_serial_and_a_merged_range_survives_a_rewrite() {
        use crate::workbook::{CellValue, NumFmt};
        let book = crate::workbook::parse(&serde_json::json!({
            "title": "Spend",
            "sheets": [{
                "name": "Spend",
                "columns": ["Date", "Amount"],
                "rows": [["4 Mar 2026", "£1,200"], ["2026-03-05", "£300"]],
                "total": true,
                "merged": ["A1:B1"]
            }]
        }))
        .unwrap();
        let sheet = &book.sheets[0];
        assert_eq!(sheet.columns[0].fmt, NumFmt::Date);
        assert_eq!(
            sheet.rows[0].cells[0].value,
            CellValue::Number(46085.0),
            "4 March 2026 is the serial Excel stores"
        );
        assert_eq!(sheet.rows[0].cells[1].value, CellValue::Number(1200.0));

        let path = scratch("spend.xlsx");
        crate::workbook::write(&book, &path).unwrap();
        let read = crate::workbook_read::read(&path).unwrap();
        assert_eq!(read.sheets[0].merged, vec!["A1:B1".to_string()]);
        assert!(read.sheets[0].total, "the total row comes back as a rule, not a row");
        assert_eq!(read.sheets[0].rows.len(), 2);
        assert!(crate::ooxml::problems(&path).is_empty());
    }

    #[test]
    fn a_deck_written_in_every_layout_reads_back_and_rewrites_the_same() {
        use crate::deck;
        let deck = deck::parse(&serde_json::json!({
            "title": "Roadmap",
            "subtitle": "Q1",
            "theme": "sand",
            "slides": [
                {"layout": "title", "title": "Roadmap", "subtitle": "Q1", "kicker": "PLAN"},
                {"layout": "section", "title": "Part one", "kicker": "CONTEXT"},
                {"layout": "bullets", "title": "We shipped", "bullets": ["One", "Two"], "subtitle": "Twelve in total", "notes": "Say this out loud"},
                {"layout": "columns", "title": "Two ways", "columns": [{"heading": "Now", "bullets": ["A", "B"]}, {"heading": "Next", "bullets": ["C"]}]},
                {"layout": "quote", "quote": "Local first", "attribution": "The team"},
                {"layout": "stats", "title": "Numbers", "metrics": [{"value": "3", "label": "weeks"}, {"value": "12", "label": "files"}]},
                {"layout": "steps", "title": "How", "steps": [{"title": "Plan", "detail": "Write it"}, {"title": "Build", "detail": "Test it"}]},
                {"layout": "closing", "title": "Thanks", "subtitle": "Questions"}
            ]
        }))
        .unwrap();
        let first = scratch("roadmap.pptx");
        deck::write(&deck, &first).unwrap();

        let read = crate::deck_read::read(&first).unwrap();
        assert_eq!(read.title, deck.title);
        assert_eq!(read.theme, "sand", "the theme is read back from its colours");
        assert_eq!(read.slides.len(), deck.slides.len());
        for (before, after) in deck.slides.iter().zip(read.slides.iter()) {
            assert_eq!(after.layout, before.layout, "\"{}\" lost its layout", before.title);
            assert_eq!(after.title, before.title);
            assert_eq!(after.kicker, before.kicker);
            assert_eq!(after.subtitle, before.subtitle);
            assert_eq!(after.notes, before.notes);
            assert_eq!(after.quote, before.quote);
            assert_eq!(after.attribution, before.attribution);
            let bullets = |slide: &crate::deck::Slide| {
                slide
                    .bullets
                    .iter()
                    .map(|bullet| (bullet.text.clone(), bullet.level))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bullets(after), bullets(before));
            let metrics = |slide: &crate::deck::Slide| {
                slide
                    .metrics
                    .iter()
                    .map(|metric| (metric.value.clone(), metric.label.clone()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(metrics(after), metrics(before));
            let steps = |slide: &crate::deck::Slide| {
                slide
                    .steps
                    .iter()
                    .map(|step| (step.title.clone(), step.detail.clone()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(steps(after), steps(before));
            for (next, was) in after.columns.iter().zip(before.columns.iter()) {
                assert_eq!(next.heading, was.heading);
                assert_eq!(next.bullets.len(), was.bullets.len());
            }
        }

        let second = scratch("roadmap-again.pptx");
        deck::write(&read, &second).unwrap();
        for index in 1..=deck.slides.len() {
            let name = format!("ppt/slides/slide{index}.xml");
            assert_eq!(
                part(&first, &name),
                part(&second, &name),
                "{name} changed when the deck was read and written again"
            );
        }
    }

    /// Rebuild a package with parts added and text patched, so a test can make
    /// the kind of file another program would have written.
    fn rezip(
        base: &std::path::Path,
        out: &std::path::Path,
        add: &[(&str, &str, &str)],
        patch: &[(&str, &str, &str)],
    ) {
        use std::io::{Read, Write};
        let file = std::fs::File::open(base).unwrap();
        let mut archive = zip::ZipArchive::new(file).unwrap();
        let mut entries: Vec<(String, Vec<u8>)> = Vec::new();
        for index in 0..archive.len() {
            let mut entry = archive.by_index(index).unwrap();
            let name = entry.name().to_string();
            let mut data = Vec::new();
            entry.read_to_end(&mut data).unwrap();
            entries.push((name, data));
        }
        drop(archive);
        for (name, find, replace) in patch {
            if let Some(entry) = entries.iter_mut().find(|(entry, _)| entry == name) {
                let text = String::from_utf8_lossy(&entry.1).replace(find, replace);
                entry.1 = text.into_bytes();
            }
        }
        for (name, content_type, body) in add {
            entries.push((name.to_string(), body.as_bytes().to_vec()));
            if let Some(types) = entries
                .iter_mut()
                .find(|(entry, _)| entry == "[Content_Types].xml")
            {
                let text = String::from_utf8_lossy(&types.1).replace(
                    "</Types>",
                    &format!("<Override PartName=\"/{name}\" ContentType=\"{content_type}\"/></Types>"),
                );
                types.1 = text.into_bytes();
            }
        }
        let writer = std::fs::File::create(out).unwrap();
        let mut zip = zip::ZipWriter::new(writer);
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for (name, data) in entries {
            zip.start_file(name, options).unwrap();
            zip.write_all(&data).unwrap();
        }
        zip.finish().unwrap();
    }

    #[test]
    fn a_chart_written_on_a_sheet_reads_back_and_rewrites_the_same() {
        use crate::workbook::{self, ChartKind};
        let book = workbook::parse(&serde_json::json!({
            "title": "Spend",
            "sheets": [{
                "name": "Spend",
                "columns": ["Month", "Budget", "Actual"],
                "rows": [["Jan", "1200", "1350"], ["Feb", "1200", "900"], ["Mar", "1300", "1310"]],
                "chart": {"kind": "line", "title": "Spend by month", "series": ["Actual"]}
            }]
        }))
        .unwrap();
        let first = scratch("chart.xlsx");
        workbook::write(&book, &first).unwrap();
        assert!(crate::ooxml::problems(&first).is_empty(), "the package is sound");

        let chart = part(&first, "xl/charts/loader1.xml");
        assert!(chart.contains("<c:lineChart"), "the kind reaches the file");
        assert!(chart.contains("Spend by month"), "so does the title");
        assert!(
            chart.contains("'Spend'!$C$2:$C$4"),
            "the values are the column the chart names: {chart}"
        );
        assert!(
            chart.contains("'Spend'!$A$2:$A$4"),
            "the labels are the first column"
        );
        let drawing = part(&first, "xl/drawings/loader1.xml");
        assert!(drawing.contains("r:id=\"rId1\""));
        assert!(
            drawing.contains("<xdr:from><xdr:col>4</xdr:col>"),
            "the drawing starts one column past the three the table uses: {drawing}"
        );
        assert!(
            drawing.contains("<xdr:row>0</xdr:row>"),
            "and level with the header, not over a data row"
        );
        let sheet = part(&first, "xl/worksheets/sheet1.xml");
        assert!(sheet.contains("<drawing r:id=\"rIdLoader1\"/>"));
        assert!(
            sheet.contains("xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\""),
            "the sheet declares the prefix its drawing attribute uses: {sheet}"
        );

        let read = crate::workbook_read::read(&first).unwrap();
        let chart = read.sheets[0].chart.clone().expect("the chart comes back");
        assert_eq!(chart.kind, ChartKind::Line);
        assert_eq!(chart.title, "Spend by month");
        assert_eq!(chart.series, vec![2], "the plotted column is read back");

        let second = scratch("chart-again.xlsx");
        workbook::write(&read, &second).unwrap();
        assert!(crate::ooxml::problems(&second).is_empty());
        assert_eq!(
            part(&first, "xl/charts/loader1.xml"),
            part(&second, "xl/charts/loader1.xml"),
            "reading a chart and writing it back changed it"
        );
        assert_eq!(
            part(&first, "xl/worksheets/sheet1.xml"),
            part(&second, "xl/worksheets/sheet1.xml"),
            "the sheet that draws the chart changed"
        );
    }

    #[test]
    fn an_edit_keeps_a_pivot_a_foreign_drawing_and_its_props() {
        use crate::workbook;
        let book = workbook::parse(&serde_json::json!({
            "title": "Spend",
            "sheets": [{"name": "Spend", "columns": ["Item", "Cost"], "rows": [["Paper", "12"]]}]
        }))
        .unwrap();
        let base = scratch("plain.xlsx");
        workbook::write(&book, &base).unwrap();

        // The parts another program would have added: a pivot cache, a drawing
        // holding a chart this build does not write, and the relationships that
        // tie them to the sheet.
        let foreign = scratch("foreign.xlsx");
        rezip(
            &base,
            &foreign,
            &[
                (
                    "xl/drawings/drawing1.xml",
                    "application/vnd.openxmlformats-officedocument.drawing+xml",
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><xdr:wsDr xmlns:xdr=\"http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing\"/>\n",
                ),
                (
                    "xl/drawings/_rels/drawing1.xml.rels",
                    "application/vnd.openxmlformats-package.relationships+xml",
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart\" Target=\"../charts/chart1.xml\"/></Relationships>",
                ),
                (
                    "xl/charts/chart1.xml",
                    "application/vnd.openxmlformats-officedocument.drawingml.chart+xml",
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><c:chartSpace xmlns:c=\"http://schemas.openxmlformats.org/drawingml/2006/chart\"><c:chart><c:plotArea><c:radarChart/></c:plotArea></c:chart></c:chartSpace>\n",
                ),
                (
                    "xl/pivotCache/pivotCacheDefinition1.xml",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.pivotCacheDefinition+xml",
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><pivotCacheDefinition xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" refreshOnLoad=\"1\"/>\n",
                ),
                (
                    "xl/worksheets/_rels/sheet1.xml.rels",
                    "application/vnd.openxmlformats-package.relationships+xml",
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing\" Target=\"../drawings/drawing1.xml\"/></Relationships>",
                ),
            ],
            &[("xl/worksheets/sheet1.xml", "</worksheet>", "<drawing r:id=\"rId1\"/></worksheet>")],
        );

        let read = crate::workbook_read::read(&foreign).expect("a workbook with a pivot is not refused");
        assert_eq!(read.sheets[0].name, "Spend");
        assert_eq!(
            read.sheets[0].rows[0].cells[0].value,
            crate::workbook::CellValue::Text("Paper".to_string()),
            "the data is still read"
        );
        assert_eq!(
            read.sheets[0].rels.len(),
            1,
            "the sheet keeps the relationship its extra names"
        );
        assert!(
            read.sheets[0].extras.iter().any(|extra| extra.contains("<drawing")),
            "the drawing element is kept, not dropped"
        );
        let kept: Vec<&str> = read.parts.iter().map(|(name, _, _)| name.as_str()).collect();
        for name in [
            "xl/charts/chart1.xml",
            "xl/drawings/drawing1.xml",
            "xl/pivotCache/pivotCacheDefinition1.xml",
        ] {
            assert!(kept.contains(&name), "{name} was lost on read");
        }

        let again = scratch("foreign-again.xlsx");
        workbook::write(&read, &again).unwrap();
        assert!(crate::ooxml::problems(&again).is_empty(), "the rewrite is a sound package");
        for name in [
            "xl/charts/chart1.xml",
            "xl/drawings/drawing1.xml",
            "xl/drawings/_rels/drawing1.xml.rels",
            "xl/pivotCache/pivotCacheDefinition1.xml",
        ] {
            assert_eq!(
                part(&foreign, name),
                part(&again, name),
                "{name} did not survive the rewrite"
            );
        }
        // The sheet's rels are written again, so the declaration around them is
        // the writer's; the relationship itself is the one that was read.
        assert!(part(&again, "xl/worksheets/_rels/sheet1.xml.rels")
            .contains("Target=\"../drawings/drawing1.xml\""));
        assert!(part(&again, "xl/worksheets/sheet1.xml").contains("<drawing r:id=\"rId1\"/>"));
        assert!(part(&again, "[Content_Types].xml").contains("pivotCacheDefinition+xml"));
    }

    #[test]
    fn a_kept_chart_and_a_merged_header_come_through_an_edit_that_drops_a_note_and_a_total() {
        use crate::workbook::{self, CellValue};
        let book = workbook::parse(&serde_json::json!({
            "title": "Spend",
            "sheets": [{
                "name": "Spend",
                "columns": ["Month", "Actual"],
                "rows": [["Jan", "1350"], ["Feb", "900"], ["Mar", "1310"]],
                "merged": ["A1:B1"],
                "total": true,
                "note": "Estimates, not invoices."
            }]
        }))
        .unwrap();
        let base = scratch("merged-base.xlsx");
        workbook::write(&book, &base).unwrap();

        // The file the user has: a chart this build did not write, drawn over
        // the same rows, with a merged header above them.
        let foreign = scratch("merged-foreign.xlsx");
        rezip(
            &base,
            &foreign,
            &[
                (
                    "xl/drawings/drawing1.xml",
                    "application/vnd.openxmlformats-officedocument.drawing+xml",
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><xdr:wsDr xmlns:xdr=\"http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing\"/>\n",
                ),
                (
                    "xl/drawings/_rels/drawing1.xml.rels",
                    "application/vnd.openxmlformats-package.relationships+xml",
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart\" Target=\"../charts/chart1.xml\"/></Relationships>",
                ),
                (
                    "xl/charts/chart1.xml",
                    "application/vnd.openxmlformats-officedocument.drawingml.chart+xml",
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><c:chartSpace xmlns:c=\"http://schemas.openxmlformats.org/drawingml/2006/chart\"><c:chart><c:plotArea><c:barChart><c:ser><c:cat><c:strRef><c:f>'Spend'!$A$2:$A$4</c:f></c:strRef></c:cat><c:val><c:numRef><c:f>'Spend'!$B$2:$B$4</c:f></c:numRef></c:val></c:ser></c:barChart></c:plotArea></c:chart></c:chartSpace>\n",
                ),
                (
                    "xl/worksheets/_rels/sheet1.xml.rels",
                    "application/vnd.openxmlformats-package.relationships+xml",
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing\" Target=\"../drawings/drawing1.xml\"/></Relationships>",
                ),
            ],
            &[(
                "xl/worksheets/sheet1.xml",
                "</worksheet>",
                "<drawing r:id=\"rId1\"/></worksheet>",
            )],
        );

        let mut read = crate::workbook_read::read(&foreign).expect("a chart is not a reason to refuse");
        assert_eq!(read.sheets[0].merged, vec!["A1:B1".to_string()], "the merge is read");
        assert!(read.sheets[0].total);
        assert_eq!(read.sheets[0].note, "Estimates, not invoices.");
        assert_eq!(
            read.sheets[0].rows.len(),
            3,
            "the total and note rows are rules and text, not data"
        );
        assert!(read.sheets[0].extras.iter().any(|extra| extra.contains("<drawing")));

        // The edit an `edit_workbook` call makes, then the write it ends with.
        read.sheets[0].rows[1].cells[1].value = CellValue::Number(950.0);
        let again = scratch("merged-again.xlsx");
        workbook::write(&read, &again).unwrap();

        assert!(crate::ooxml::problems(&again).is_empty(), "the rewrite is sound");
        let sheet = part(&again, "xl/worksheets/sheet1.xml");
        assert!(sheet.contains("<mergeCell ref=\"A1:B1\"/>"), "the merge came back");
        assert!(sheet.contains("<drawing r:id=\"rId1\"/>"), "and so did the chart's anchor");
        assert!(sheet.contains("950"), "the edit reached its cell");

        // The kept chart is untouched bytes, so its categories still point at the
        // three data rows even though the total and note rows were dropped and
        // re-added around them.
        let chart = part(&again, "xl/charts/chart1.xml");
        assert_eq!(chart, part(&foreign, "xl/charts/chart1.xml"));
        assert!(chart.contains("'Spend'!$A$2:$A$4"), "{chart}");
        assert!(chart.contains("'Spend'!$B$2:$B$4"), "{chart}");

        // And the chart is still the one that is read, not mistaken for ours.
        let second = crate::workbook_read::read(&again).unwrap();
        assert!(second.sheets[0].chart.is_none(), "a foreign chart stays unmodelled");
        assert_eq!(second.parts.len(), read.parts.len(), "nothing was duplicated");
    }

    #[test]
    fn every_shape_a_document_writer_emits_comes_back_the_same() {
        let original = every_shape();
        let first = scratch("original.docx");
        document::write(&original, &first).unwrap();

        let read = docx_read::read(&first).unwrap();
        assert_eq!(read.title, original.title);
        assert_eq!(read.subtitle, original.subtitle);
        assert_eq!(read.blocks, original.blocks, "a rewrite would change the body");
        assert_eq!(read.cover, original.cover, "the title page was not recognised");
        assert_eq!(read.contents, original.contents, "the contents list was not recognised");

        // And the second write is the same file: nothing is lost on a rewrite.
        let second = scratch("rewritten.docx");
        document::write(&read, &second).unwrap();
        assert_eq!(
            part(&first, "word/document.xml"),
            part(&second, "word/document.xml"),
            "reading a document and writing it back changed the page"
        );
    }
}

#[cfg(test)]
mod tests {
    use crate::{deck, document, ooxml, workbook};

    #[test]
    fn every_format_can_be_written_and_validated() {
        let root = std::env::temp_dir().join(format!("jynuu-office-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let deck = deck::parse(&serde_json::json!({
            "title": "Update",
            "slides": [{"layout": "bullets", "title": "We shipped", "bullets": ["One", "Two"]}]
        }))
        .unwrap();
        deck::write(&deck, &root.join("update.pptx")).unwrap();

        let doc = document::parse(&serde_json::json!({
            "title": "Memo",
            "blocks": [{"kind": "paragraph", "text": "Short."}]
        }))
        .unwrap();
        document::write(&doc, &root.join("memo.docx")).unwrap();

        let book = workbook::parse(&serde_json::json!({
            "sheets": [{"name": "Sheet 1", "columns": ["Item"], "rows": [["One"]]}]
        }))
        .unwrap();
        workbook::write(&book, &root.join("book.xlsx")).unwrap();

        for name in ["update.pptx", "memo.docx", "book.xlsx"] {
            let path = root.join(name);
            assert!(path.is_file(), "{name} was not written");
            assert!(ooxml::problems(&path).is_empty(), "{name} has a problem");
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}
