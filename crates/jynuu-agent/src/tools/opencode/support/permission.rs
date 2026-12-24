//! Bridge between OpenCode's `Permission.assert({ action: "edit", metadata: {
//! files: [preview] } })` and this app's `DiffPreview` approval card.

use super::diff::file_diff;
use jynuu_protocol::DiffPreview;

/// The approval-card preview for an edit or write, built with OpenCode's
/// `fileDiff`.
pub fn edit_preview(file: &str, before: &str, after: &str, status: &str) -> DiffPreview {
    let diff = file_diff(file, before, after, status);
    DiffPreview {
        path: diff.file,
        diff: diff.patch,
        added: diff.additions,
        removed: diff.deletions,
        rows: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_carries_the_opencode_patch_and_counts() {
        let preview = edit_preview("src/a.rs", "let a = 1;\n", "let a = 2;\n", "modified");
        assert_eq!(preview.path, "src/a.rs");
        assert_eq!(preview.added, 1);
        assert_eq!(preview.removed, 1);
        assert!(preview.diff.starts_with("Index: src/a.rs\n"));
    }
}
