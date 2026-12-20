//! Port of OpenCode `packages/util/src/bom.ts`,
//! `packages/util/src/text-boundary.ts`, and the line-ending helpers in
//! `packages/core/src/tool/plugin/edit.ts`.

/// `Bom.split`: strip every leading U+FEFF and report whether any was present.
pub fn bom_split(text: &str) -> (bool, &str) {
    let stripped = text.trim_start_matches('\u{FEFF}');
    (stripped.len() != text.len(), stripped)
}

/// `Bom.join`: strip leading BOMs then emit exactly one when requested.
pub fn bom_join(text: &str, bom: bool) -> String {
    let (_, stripped) = bom_split(text);
    if bom {
        format!("\u{FEFF}{stripped}")
    } else {
        stripped.to_string()
    }
}

/// `Bom.has`: the UTF-8 encoding of U+FEFF.
pub fn bom_has(content: &[u8]) -> bool {
    content.first() == Some(&0xef) && content.get(1) == Some(&0xbb) && content.get(2) == Some(&0xbf)
}

/// `new TextDecoder("utf-8", { ignoreBOM: true }).decode(content)`: keep a BOM
/// as U+FEFF and replace invalid bytes with U+FFFD.
pub fn decode_ignore_bom(content: &[u8]) -> String {
    String::from_utf8_lossy(content).into_owned()
}

/// `Bom.decodeBytes`.
pub fn bom_decode_bytes(content: &[u8]) -> (bool, String) {
    let decoded = decode_ignore_bom(content);
    let (bom, text) = bom_split(&decoded);
    (bom, text.to_string())
}

/// `Bom.syncBytes`: the decoded text and, when the bytes on disk differ from
/// the canonical BOM form, the bytes to write back.
pub fn bom_sync_bytes(content: &[u8], bom: bool) -> (String, Option<Vec<u8>>) {
    let decoded = decode_ignore_bom(content);
    let (_, current) = bom_split(&decoded);
    let canonical = if bom {
        format!("\u{FEFF}{current}")
    } else {
        current.to_string()
    };
    let bytes = if decoded == canonical {
        None
    } else {
        Some(canonical.into_bytes())
    };
    (current.to_string(), bytes)
}

/// `isUtf8`: strict UTF-8 validation (no replacement).
pub fn is_utf8(content: &[u8]) -> bool {
    std::str::from_utf8(content).is_ok()
}

/// `TextBoundary.head`: the first `limit` UTF-16 code units, never cutting a
/// surrogate pair in half.
pub fn text_boundary_head(text: &str, limit: usize) -> String {
    let units: Vec<u16> = text.encode_utf16().collect();
    if units.len() <= limit {
        return text.to_string();
    }
    if limit == 0 {
        return String::new();
    }
    let code = units[limit - 1];
    let cut = if (0xd800..=0xdbff).contains(&code) {
        limit - 1
    } else {
        limit
    };
    String::from_utf16_lossy(&units[..cut])
}

/// `TextBoundary.tail`: the last `limit` UTF-16 code units, never cutting a
/// surrogate pair in half.
pub fn text_boundary_tail(text: &str, limit: usize) -> String {
    let units: Vec<u16> = text.encode_utf16().collect();
    if units.len() <= limit {
        return text.to_string();
    }
    let start = units.len() - limit;
    let code = units[start];
    let from = if (0xdc00..=0xdfff).contains(&code) {
        start + 1
    } else {
        start
    };
    String::from_utf16_lossy(&units[from..])
}

/// `hasBareLf`: true when any `\n` is not preceded by `\r`.
pub fn has_bare_lf(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes
        .iter()
        .enumerate()
        .any(|(index, byte)| *byte == b'\n' && (index == 0 || bytes[index - 1] != b'\r'))
}

/// `lineEnding`: the dominant line ending, or `fallback` when there is none or
/// a tie.
pub fn line_ending(text: &str, fallback: &str) -> String {
    if !text.contains("\r\n") {
        return if text.contains('\n') {
            "\n".to_string()
        } else {
            fallback.to_string()
        };
    }
    let crlf_count = text.matches("\r\n").count();
    let lf_count = text.matches('\n').count() - crlf_count;
    if crlf_count == lf_count {
        fallback.to_string()
    } else if crlf_count > lf_count {
        "\r\n".to_string()
    } else {
        "\n".to_string()
    }
}

/// `countBefore`: number of sorted positions strictly before `offset`.
pub fn count_before(positions: &[usize], offset: usize) -> usize {
    positions.partition_point(|position| *position < offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bom_split_and_join_follow_the_ts_rules() {
        assert_eq!(bom_split("\u{feff}\u{feff}hello"), (true, "hello"));
        assert_eq!(bom_split("hello"), (false, "hello"));
        assert_eq!(bom_join("hello", true), "\u{feff}hello");
        assert_eq!(bom_join("\u{feff}hello", true), "\u{feff}hello");
        assert_eq!(bom_join("\u{feff}hello", false), "hello");
    }

    #[test]
    fn bom_has_detects_utf8_bom_bytes() {
        assert!(bom_has(&[0xef, 0xbb, 0xbf, b'a']));
        assert!(!bom_has(b"abc"));
        assert!(!bom_has(&[0xef, 0xbb]));
    }

    #[test]
    fn sync_bytes_returns_unchanged_when_canonical() {
        let (text, bytes) = bom_sync_bytes(b"hello", false);
        assert_eq!(text, "hello");
        assert!(bytes.is_none());

        let (text, bytes) = bom_sync_bytes(&[0xef, 0xbb, 0xbf, b'h', b'i'], false);
        assert_eq!(text, "hi");
        assert_eq!(bytes.as_deref(), Some(&b"hi"[..]));

        let (text, bytes) = bom_sync_bytes(b"hi", true);
        assert_eq!(text, "hi");
        assert_eq!(bytes.unwrap(), "\u{feff}hi".as_bytes());
    }

    #[test]
    fn decode_bytes_strips_bom_and_keeps_text() {
        let (bom, text) = bom_decode_bytes(&[0xef, 0xbb, 0xbf, b'a', b'b']);
        assert!(bom);
        assert_eq!(text, "ab");
    }

    #[test]
    fn is_utf8_rejects_invalid_bytes() {
        assert!(is_utf8("ok".as_bytes()));
        assert!(!is_utf8(&[0xff, 0xfe]));
    }

    #[test]
    fn head_and_tail_never_split_surrogate_pairs() {
        assert_eq!(text_boundary_head("abcdef", 3), "abc");
        assert_eq!(text_boundary_head("😀x", 1), "");
        assert_eq!(text_boundary_head("😀x", 2), "😀");
        assert_eq!(text_boundary_tail("x😀", 1), "");
        assert_eq!(text_boundary_tail("x😀", 2), "😀");
    }

    #[test]
    fn line_ending_picks_the_dominant_ending() {
        assert_eq!(line_ending("a\r\nb\r\nc", "\n"), "\r\n");
        assert_eq!(line_ending("a\nb\nc", "\r\n"), "\n");
        assert_eq!(line_ending("a\r\nb\n", "\n"), "\n");
        assert_eq!(line_ending("no newline", "\n"), "\n");
        assert!(has_bare_lf("a\nb"));
        assert!(!has_bare_lf("a\r\nb"));
        assert!(has_bare_lf("\nb"));
    }

    #[test]
    fn count_before_is_strictly_before() {
        let positions = [0, 2, 5, 9];
        assert_eq!(count_before(&positions, 0), 0);
        assert_eq!(count_before(&positions, 2), 1);
        assert_eq!(count_before(&positions, 10), 4);
    }
}
