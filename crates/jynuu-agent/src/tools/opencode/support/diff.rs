//! Port of OpenCode `packages/core/src/tool/plugin/file-diff.ts`.

use similar::{ChangeTag, TextDiff};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileDiff {
    pub file: String,
    pub patch: String,
    pub status: String,
    pub additions: usize,
    pub deletions: usize,
}

/// `fileDiff(file, before, after, status = "modified")`.
pub fn file_diff(file: &str, before: &str, after: &str, status: &str) -> FileDiff {
    if before.is_empty() || after.is_empty() {
        return whole(file, before, after, status);
    }
    let diff = TextDiff::from_lines(before, after);
    let mut additions = 0;
    let mut deletions = 0;
    for change in diff.iter_all_changes() {
        match change.tag() {
            ChangeTag::Insert => additions += 1,
            ChangeTag::Delete => deletions += 1,
            ChangeTag::Equal => {}
        }
    }
    let body = diff.unified_diff().header(file, file).to_string();
    let patch = format!("Index: {file}\n{}\n{body}", "=".repeat(67));
    FileDiff {
        file: file.to_string(),
        patch,
        status: status.to_string(),
        additions,
        deletions,
    }
}

/// A change from or to an empty file is every line added or removed: the patch
/// `structuredPatch` would build, without diffing.
fn whole(file: &str, before: &str, after: &str, status: &str) -> FileDiff {
    let header = format!("Index: {file}\n{}\n--- {file}\n+++ {file}\n", "=".repeat(67));
    let added = before.is_empty();
    let text = if added { after } else { before };
    if text.is_empty() {
        return FileDiff {
            file: file.to_string(),
            patch: header,
            status: status.to_string(),
            additions: 0,
            deletions: 0,
        };
    }
    let sign = if added { "+" } else { "-" };
    let ended = text.ends_with('\n');
    let body = if ended { &text[..text.len() - 1] } else { text };
    let count = body.matches('\n').count() + 1;
    let range = if added {
        format!("@@ -0,0 +1,{count} @@")
    } else {
        format!("@@ -1,{count} +0,0 @@")
    };
    let signed = body.replace('\n', &format!("\n{sign}"));
    let patch = format!(
        "{header}{range}\n{sign}{signed}\n{}",
        if ended { "" } else { "\\ No newline at end of file\n" }
    );
    FileDiff {
        file: file.to_string(),
        patch,
        status: status.to_string(),
        additions: if added { count } else { 0 },
        deletions: if added { 0 } else { count },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_modified_file_gets_the_index_header_and_counts() {
        let diff = file_diff("a.txt", "one\ntwo\n", "one\nthree\n", "modified");
        assert!(diff.patch.starts_with(&format!("Index: a.txt\n{}\n--- a.txt\n+++ a.txt\n", "=".repeat(67))));
        assert_eq!((diff.additions, diff.deletions), (1, 1));
        assert_eq!(diff.status, "modified");
    }

    #[test]
    fn an_added_file_lists_every_line_as_added() {
        let diff = file_diff("new.txt", "", "a\nb\n", "added");
        assert_eq!(diff.additions, 2);
        assert_eq!(diff.deletions, 0);
        assert!(diff.patch.contains("@@ -0,0 +1,2 @@"));
        assert!(diff.patch.contains("+a\n+b\n"));
    }

    #[test]
    fn a_deleted_file_lists_every_line_as_removed() {
        let diff = file_diff("old.txt", "a\nb", "", "deleted");
        assert_eq!(diff.additions, 0);
        assert_eq!(diff.deletions, 2);
        assert!(diff.patch.contains("@@ -1,2 +0,0 @@"));
        assert!(diff.patch.ends_with("\\ No newline at end of file\n"));
    }

    #[test]
    fn empty_to_empty_has_only_the_header() {
        let diff = file_diff("e.txt", "", "", "added");
        assert_eq!(diff.patch, format!("Index: e.txt\n{}\n--- e.txt\n+++ e.txt\n", "=".repeat(67)));
        assert_eq!((diff.additions, diff.deletions), (0, 0));
    }
}
