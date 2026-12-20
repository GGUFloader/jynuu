//! Port of the `Mime.essence` and `Mime.isTextual` helpers in OpenCode's
//! `mime.ts`, as used by the `webfetch` tool.

/// The bare type, lowercased and without parameters:
/// `Application/PDF; name=a.pdf` is `application/pdf`.
pub fn essence(mime: &str) -> String {
    mime.split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

/// Whether a fetched body can be decoded as text.
pub fn is_textual(mime: &str) -> bool {
    mime.is_empty()
        || mime.starts_with("text/")
        || mime == "application/json"
        || mime.ends_with("+json")
        || mime == "application/xml"
        || mime.ends_with("+xml")
        || mime == "application/javascript"
        || mime == "application/x-javascript"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn essence_strips_parameters_and_case() {
        assert_eq!(essence("Application/PDF; name=a.pdf"), "application/pdf");
        assert_eq!(essence("text/html; charset=utf-8"), "text/html");
        assert_eq!(essence(""), "");
    }

    #[test]
    fn textual_covers_text_json_xml_and_javascript() {
        assert!(is_textual(""));
        assert!(is_textual("text/plain"));
        assert!(is_textual("application/json"));
        assert!(is_textual("application/ld+json"));
        assert!(is_textual("application/xml"));
        assert!(is_textual("image/svg+xml"));
        assert!(is_textual("application/javascript"));
        assert!(is_textual("application/x-javascript"));
        assert!(!is_textual("image/png"));
        assert!(!is_textual("application/pdf"));
        assert!(!is_textual("application/octet-stream"));
    }
}
