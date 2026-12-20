//! Port of `entities@4.4.0` `lib/decode.js` and `lib/decode_codepoint.js`,
//! the entity decoder `htmlparser2@8.0.2` tokenizes HTML with.

pub use super::entities_data::HTML_TREE;

/// Bits of a trie node that hold how many bytes its value takes.
pub const VALUE_LENGTH: u16 = 49152;
/// Bits of a trie node that hold how many branches it has.
pub const BRANCH_LENGTH: u16 = 16256;
/// Bits of a trie node that hold its jump table offset.
pub const JUMP_TABLE: u16 = 127;

/// Walk one step of the packed entity trie. `current` is the node at
/// `node_idx`, `ch` the next character. Returns the next node index, or `-1`.
pub fn determine_branch(tree: &[u16], current: u16, node_idx: usize, ch: u32) -> i32 {
    let branch_count = ((current & BRANCH_LENGTH) >> 7) as usize;
    let jump_offset = (current & JUMP_TABLE) as u32;
    if branch_count == 0 {
        // Single branch encoded in the jump offset.
        return if jump_offset != 0 && ch == jump_offset { node_idx as i32 } else { -1 };
    }
    if jump_offset != 0 {
        // Multiple branches encoded in a jump table.
        let value = ch as i64 - jump_offset as i64;
        if value < 0 || value >= branch_count as i64 {
            return -1;
        }
        return tree[node_idx + value as usize] as i32 - 1;
    }
    // Multiple branches encoded in a sorted dictionary.
    let mut lo = node_idx as isize;
    let mut hi = lo + branch_count as isize - 1;
    while lo <= hi {
        let mid = ((lo + hi) >> 1) as usize;
        let mid_val = tree[mid] as u32;
        if mid_val < ch {
            lo = mid as isize + 1;
        } else if mid_val > ch {
            hi = mid as isize - 1;
        } else {
            return tree[mid + branch_count] as i32;
        }
    }
    -1
}

/// `replaceCodePoint` from `decode_codepoint.js`: surrogates and values past
/// Unicode become U+FFFD, and the Windows-1252 control range is remapped.
pub fn replace_code_point(code_point: u32) -> u32 {
    if (0xd800..=0xdfff).contains(&code_point) || code_point > 0x10ffff {
        return 0xfffd;
    }
    match code_point {
        0 => 65533,
        128 => 8364,
        130 => 8218,
        131 => 402,
        132 => 8222,
        133 => 8230,
        134 => 8224,
        135 => 8225,
        136 => 710,
        137 => 8240,
        138 => 352,
        139 => 8249,
        140 => 338,
        142 => 381,
        145 => 8216,
        146 => 8217,
        147 => 8220,
        148 => 8221,
        149 => 8226,
        150 => 8211,
        151 => 8212,
        152 => 732,
        153 => 8482,
        154 => 353,
        155 => 8250,
        156 => 339,
        158 => 382,
        159 => 376,
        other => other,
    }
}

/// `fromCodePoint` from `decode_codepoint.js` for a scalar value.
pub fn from_code_point(code_point: u32) -> String {
    char::from_u32(code_point)
        .map(|ch| ch.to_string())
        .unwrap_or_else(|| "\u{fffd}".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaces_control_and_invalid_code_points() {
        assert_eq!(replace_code_point(0), 0xfffd);
        assert_eq!(replace_code_point(0x80), 0x20ac);
        assert_eq!(replace_code_point(0xd800), 0xfffd);
        assert_eq!(replace_code_point(0x110000), 0xfffd);
        assert_eq!(replace_code_point('A' as u32), 'A' as u32);
    }

    #[test]
    fn builds_scalars_from_code_points() {
        assert_eq!(from_code_point(0x26), "&");
        assert_eq!(from_code_point(0xe9), "é");
        assert_eq!(from_code_point(0x1f600), "😀");
        assert_eq!(from_code_point(0xd800), "\u{fffd}");
    }

    #[test]
    fn trie_has_branches_for_ascii_entity_names() {
        let first = HTML_TREE[0];
        let node = determine_branch(HTML_TREE, first, 1, 'a' as u32);
        assert!(node >= 0);
        assert_eq!(determine_branch(HTML_TREE, first, 1, '#' as u32), -1);
    }
}
