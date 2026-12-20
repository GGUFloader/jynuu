//! Feedback: a form in the app, an issue on GitHub.
//!
//! The app is local-first and has no server of its own, so there is nobody to
//! receive a message. What it does have is a repository, and a GitHub issue is
//! where a bug report from a desktop app belongs anyway - it is searchable, it
//! has a number to quote, and the reporter keeps a copy.
//!
//! Two ways to land one, and the choice is the deployment's rather than the
//! user's:
//!
//! * **`github_issue`** - `JYNUU_FEEDBACK_TOKEN` is set, so the server files
//!   the issue itself with the API. The user presses Send and is done.
//! * **`browser`** - no token, which is the default and the only option for a
//!   build that ships to other people. The server hands back a prefilled
//!   `issues/new` URL, the app opens it, and the user presses Submit on GitHub.
//!   A token cannot be shipped in a binary - anyone can read it out - so this
//!   is not a fallback, it is the correct default. It also gives the reporter
//!   one last look at what is about to be public, which a bug report containing
//!   a machine's paths deserves.
//!
//! `JYNUU_FEEDBACK_REPO` overrides the repository. The token is read from the
//! environment and never stored in `AppConfig`, so it cannot be printed by a
//! `Debug` of the config or handed to anything that serializes one.

use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Where feedback goes unless the environment names somewhere else.
pub const DEFAULT_REPO: &str = "GGUFloader/jynuu";

/// The longest message the form will file. Longer is clipped rather than
/// refused: a person who pasted a stack trace should not have to guess where
/// the limit was.
pub const MAX_MESSAGE_CHARS: usize = 8_000;

/// The longest title taken from the message's first line.
const MAX_TITLE_CHARS: usize = 72;

#[derive(Debug, Clone, Deserialize)]
pub struct Feedback {
    /// `bug`, `idea` or `other`. Anything else is treated as `other` rather
    /// than refused: the kind only picks a label, and losing the message over a
    /// label would be the wrong trade.
    #[serde(default)]
    pub kind: String,
    pub message: String,
    /// What the app chose to say about itself. Composed by the client so the
    /// reporter can see it before it is sent.
    #[serde(default)]
    pub details: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Delivery {
    /// `github_issue` when the server filed it, `browser` when the app has to
    /// open a prefilled form.
    pub delivery: &'static str,
    pub url: String,
    /// The issue number, when the server filed it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub number: Option<u64>,
    /// Something to tell the reporter, when the server tried and could not.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl Delivery {
    fn browser(url: String, note: Option<String>) -> Self {
        Self { delivery: "browser", url, number: None, note }
    }
}

/// The three kinds the form offers, and the label each carries on GitHub.
fn kind_of(raw: &str) -> (&'static str, &'static str) {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bug" => ("Bug", "bug"),
        "idea" => ("Idea", "enhancement"),
        _ => ("Feedback", "feedback"),
    }
}

/// The issue title: the kind, and the first line of what was written.
///
/// The first line rather than the whole message, because a title is a label on
/// a list and a paragraph there is unreadable. An empty first line - someone
/// started with a blank - falls through to the kind alone.
pub fn title(feedback: &Feedback) -> String {
    let (kind, _) = kind_of(&feedback.kind);
    let first = feedback
        .message
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    let clipped: String = first.chars().take(MAX_TITLE_CHARS).collect();
    if clipped.is_empty() {
        return format!("[{kind}]");
    }
    if first.chars().count() > MAX_TITLE_CHARS {
        return format!("[{kind}] {clipped}…");
    }
    format!("[{kind}] {clipped}")
}

/// The issue body: what was written, then what the app knows about itself.
///
/// The details are fenced and labelled, so a maintainer can tell the report
/// from the machine facts at a glance and a reporter can see the two apart.
pub fn body(feedback: &Feedback) -> String {
    let mut out = feedback.message.trim().to_string();
    if let Some(details) = feedback.details.as_deref().map(str::trim) {
        if !details.is_empty() {
            out.push_str("\n\n---\n\n<details><summary>System details</summary>\n\n```\n");
            out.push_str(details);
            out.push_str("\n```\n\n</details>");
        }
    }
    out.push_str(&format!(
        "\n\n<sub>Sent from {} {} (protocol {})</sub>",
        jynuu_core::config::APP_NAME,
        jynuu_core::config::APP_VERSION,
        jynuu_protocol::PROTOCOL_VERSION
    ));
    out
}

/// The repository this build reports to.
fn repo() -> String {
    std::env::var("JYNUU_FEEDBACK_REPO")
        .ok()
        .map(|value| value.trim().trim_matches('/').to_string())
        .filter(|value| value.matches('/').count() == 1)
        .unwrap_or_else(|| DEFAULT_REPO.to_string())
}

/// The token that lets the server file the issue itself, when one is set.
fn token() -> Option<String> {
    ["JYNUU_FEEDBACK_TOKEN", "GITHUB_TOKEN"]
        .iter()
        .find_map(|name| std::env::var(name).ok())
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// The prefilled form a reporter finishes on GitHub.
///
/// Built through `Url` rather than by hand: the body is prose a person typed,
/// so it holds `&`, `#`, `+` and newlines, and every one of those means
/// something different in a query string. Encoding it by hand is how a report
/// arrives truncated at its first ampersand.
pub fn browser_url(repo: &str, feedback: &Feedback) -> String {
    let mut url = reqwest::Url::parse(&format!("https://github.com/{repo}/issues/new"))
        .expect("a repository name builds a valid URL");
    let (_, label) = kind_of(&feedback.kind);
    url.query_pairs_mut()
        .append_pair("title", &title(feedback))
        .append_pair("body", &body(feedback))
        .append_pair("labels", label);
    url.to_string()
}

/// File the issue with the API, or hand back the form.
///
/// A token that does not work is not an error the reporter should have to
/// understand: the message they wrote is still good, so the answer is the same
/// prefilled form, with a line saying why. Losing a bug report to an expired
/// token would be the worst outcome available.
pub async fn send(feedback: &Feedback) -> Result<Delivery, String> {
    let repo = repo();
    let message = feedback.message.trim();
    if message.is_empty() {
        return Err("Write something first - an empty report says nothing.".to_string());
    }
    let Some(token) = token() else {
        return Ok(Delivery::browser(browser_url(&repo, feedback), None));
    };

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|error| error.to_string())?;
    let response = client
        .post(format!("https://api.github.com/repos/{repo}/issues"))
        .bearer_auth(&token)
        // GitHub refuses a request with no user agent, and names it in the
        // error as though the request were malformed.
        .header("user-agent", "jynuu-feedback")
        .header("accept", "application/vnd.github+json")
        // No labels here, deliberately. The browser form ignores a label the
        // repository does not have, while the API answers 422 for one - so a
        // label typo would turn a good report into a failed request.
        .json(&serde_json::json!({
            "title": title(feedback),
            "body": body(feedback),
        }))
        .send()
        .await;

    match response {
        Ok(response) if response.status().is_success() => {
            let value: serde_json::Value = response
                .json()
                .await
                .map_err(|error| format!("GitHub answered with something unreadable: {error}"))?;
            Ok(Delivery {
                delivery: "github_issue",
                url: value
                    .get("html_url")
                    .and_then(|url| url.as_str())
                    .unwrap_or_default()
                    .to_string(),
                number: value.get("number").and_then(|number| number.as_u64()),
                note: None,
            })
        }
        Ok(response) => {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            let note = if status == reqwest::StatusCode::UNAUTHORIZED {
                "The GitHub token this build was given is not valid, so the report was not \
                 filed. Open the form below and press Submit there."
                    .to_string()
            } else {
                format!(
                    "GitHub refused the issue ({status}), so the report was not filed. Open the \
                     form below and press Submit there."
                )
            };
            tracing::warn!("feedback not filed: {status} {}", jynuu_core::json::clip(&text, 300));
            Ok(Delivery::browser(browser_url(&repo, feedback), Some(note)))
        }
        Err(error) => {
            tracing::warn!("feedback not filed: {error}");
            Ok(Delivery::browser(
                browser_url(&repo, feedback),
                Some(
                    "GitHub could not be reached, so the report was not filed. Open the form \
                     below and press Submit there."
                        .to_string(),
                ),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(kind: &str, message: &str) -> Feedback {
        Feedback { kind: kind.into(), message: message.into(), details: None }
    }

    #[test]
    fn a_title_is_the_kind_and_the_first_line() {
        let feedback = report("bug", "\n\n  The panel will not close  \nand here is more");
        assert_eq!(title(&feedback), "[Bug] The panel will not close");
    }

    /// A paragraph in a list of issues is unreadable, and the ellipsis is what
    /// says the title is not the whole of what was written.
    #[test]
    fn a_long_first_line_is_clipped_with_a_mark() {
        let feedback = report("idea", &"w".repeat(200));
        let title = title(&feedback);
        assert!(title.starts_with("[Idea] www"), "{title}");
        assert!(title.ends_with('…'), "{title}");
        assert!(title.chars().count() <= MAX_TITLE_CHARS + 8, "{title}");
    }

    #[test]
    fn a_message_with_no_first_line_still_has_a_title() {
        assert_eq!(title(&report("other", "   ")), "[Feedback]");
    }

    /// The report is public the moment it is filed, so what the machine knows
    /// is fenced and labelled rather than blended into what the person wrote.
    #[test]
    fn the_details_are_fenced_under_the_message() {
        let feedback = Feedback {
            kind: "bug".into(),
            message: "It crashed.".into(),
            details: Some("Model: Qwen4\nOS: windows".into()),
        };
        let body = body(&feedback);
        assert!(body.starts_with("It crashed."), "{body}");
        assert!(body.contains("<summary>System details</summary>"), "{body}");
        assert!(body.contains("Model: Qwen4\nOS: windows"), "{body}");
        assert!(body.contains(jynuu_core::config::APP_VERSION), "{body}");
    }

    #[test]
    fn a_report_without_details_is_just_the_report() {
        let body = body(&report("other", "Hello"));
        assert!(!body.contains("System details"), "{body}");
        assert!(body.contains("Hello"));
    }

    /// The bug this encoding exists for: prose holds characters that mean
    /// something else in a query string.
    #[test]
    fn a_body_of_prose_survives_the_url() {
        let feedback = Feedback {
            kind: "bug".into(),
            message: "a & b #1 + c\nline two — ünïcode".into(),
            details: Some("x=1&y=2".into()),
        };
        let url = browser_url("owner/repo", &feedback);
        let parsed = reqwest::Url::parse(&url).unwrap();
        let pairs: std::collections::HashMap<_, _> =
            parsed.query_pairs().into_owned().collect();
        assert_eq!(pairs.get("title").map(String::as_str), Some("[Bug] a & b #1 + c"));
        let body = pairs.get("body").expect("the body survives");
        assert!(body.contains("a & b #1 + c\nline two — ünïcode"), "{body}");
        assert!(body.contains("x=1&y=2"), "{body}");
        assert_eq!(parsed.path(), "/owner/repo/issues/new");
    }

    /// The label rides the browser form only: GitHub's UI ignores one the
    /// repository does not have, while the API answers 422 for it.
    #[test]
    fn each_kind_carries_its_own_label_in_the_form() {
        for (kind, label) in [("bug", "bug"), ("idea", "enhancement"), ("other", "feedback")] {
            let url = browser_url("owner/repo", &report(kind, "x"));
            let parsed = reqwest::Url::parse(&url).unwrap();
            let labels: Vec<_> = parsed.query_pairs().into_owned().collect();
            assert!(
                labels.iter().any(|(key, value)| key == "labels" && value == label),
                "{kind} should carry {label}"
            );
        }
    }

    /// An unknown kind is a label the form cannot apply, not a reason to throw
    /// away the message.
    #[test]
    fn an_unknown_kind_is_feedback() {
        assert_eq!(title(&report("complaint", "hello")), "[Feedback] hello");
    }

    #[test]
    fn an_empty_report_is_refused_before_anything_is_sent() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let error = runtime.block_on(send(&report("bug", "   \n  "))).unwrap_err();
        assert!(error.contains("Write something"), "{error}");
    }
}
