//! The project's own tests, run through the one command its manifest names.
//!
//! "Test this app" used to be answered by reading the test files: the model
//! had to pick the runner, spell the command right for the host shell, and
//! remember to put the folder in `cwd`. On Windows that is three ways to fail
//! before a test starts. This tool detects the runner from the manifest, runs
//! it with `shell`'s executor, and returns the exit code, the parsed
//! counts and the failure lines as one compact report.

use super::shell::RunCommand;
use super::{
    arg_str, Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult,
};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::Path;

pub struct RunTests;

/// What the workspace's manifest says runs the tests.
#[derive(Debug, Clone, PartialEq)]
pub struct Detected {
    pub runner: &'static str,
    pub command: String,
    /// Folder the command must run in, relative to the workspace root.
    pub cwd: String,
}

#[async_trait]
impl Tool for RunTests {
    fn name(&self) -> &'static str {
        "run_tests"
    }

    fn description(&self) -> &'static str {
        "Run the project's own tests with the runner its manifest names (Cargo, unittest/pytest, npm, go). Returns the exit code, pass/fail counts and the failure lines. Runs without an approval card; use this before reading the whole tree."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "cwd": {
                    "type": "string",
                    "description": "Folder inside the workspace to test, default the workspace root or its single project folder"
                }
            }
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Command
    }

    /// The command is detected from the project's own manifest, not invented
    /// by the model; the registry's allow list lets it run without a card.
    fn requires_approval(&self, _args: &Value) -> bool {
        true
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let requested = arg_str(&args, "cwd");
        let folder = match requested.as_deref() {
            Some(raw) => {
                let resolved = super::sandbox::resolve_workspace(&ctx.workspace, raw)?;
                if !resolved.is_dir() {
                    return Err(ToolError::Message(format!("cwd is not a folder: {raw}")));
                }
                resolved
            }
            None => ctx.workspace.clone(),
        };
        let detected = detect(&ctx.workspace, &folder).map_err(ToolError::Message)?;
        let mut run_args = json!({"command": detected.command, "cwd": detected.cwd});
        if detected.cwd.is_empty() {
            if let Some(object) = run_args.as_object_mut() {
                object.remove("cwd");
            }
        }
        let output = RunCommand.execute(ctx, run_args).await?;
        let report = summarize(&detected, &output.content);
        let summary = format!(
            "`{}` in {} - {}",
            detected.command,
            if detected.cwd.is_empty() { "." } else { detected.cwd.as_str() },
            report.headline
        );
        let content = format!("{}\n\n{}", report.body, output.content);
        Ok(ToolOutput::text(summary, content).with_full(output.full))
    }
}

pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![Box::new(RunTests)]
}

/// Find the project's test runner starting at `folder`, then one level below
/// the workspace root when the workspace is a folder of projects.
pub fn detect(workspace: &Path, folder: &Path) -> Result<Detected, String> {
    if let Some(detected) = detect_in(workspace, folder) {
        return Ok(detected);
    }
    // A workspace of several projects: `invoice-desk/`, `calculator/`, ...
    // Only when there is exactly one candidate is the choice unambiguous; two
    // candidates ask for `cwd` instead of guessing.
    let mut candidates = Vec::new();
    if let Ok(entries) = std::fs::read_dir(folder) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || matches!(name.as_str(), "target" | "node_modules" | "dist" | "build") {
                continue;
            }
            if let Some(detected) = detect_in(workspace, &path) {
                candidates.push(detected);
            }
        }
    }
    match candidates.len() {
        0 => Err(format!(
            "no test runner found in {}. Looked for Cargo.toml, go.mod, package.json, pyproject.toml and a tests/ folder. Pass cwd to name the project folder.",
            display(workspace, folder)
        )),
        1 => Ok(candidates.remove(0)),
        _ => Err(format!(
            "several projects with tests under {}: {}. Pass cwd to choose one.",
            display(workspace, folder),
            candidates
                .iter()
                .map(|item| item.cwd.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

fn detect_in(workspace: &Path, dir: &Path) -> Option<Detected> {
    let relative = relative_cwd(workspace, dir);
    if dir.join("Cargo.toml").is_file() {
        return Some(Detected {
            runner: "cargo",
            command: "cargo test".to_string(),
            cwd: relative,
        });
    }
    if dir.join("go.mod").is_file() {
        return Some(Detected {
            runner: "go",
            command: "go test ./...".to_string(),
            cwd: relative,
        });
    }
    if dir.join("package.json").is_file() {
        if let Ok(text) = std::fs::read_to_string(dir.join("package.json")) {
            if let Ok(value) = serde_json::from_str::<Value>(&text) {
                let has_test = value
                    .pointer("/scripts/test")
                    .and_then(Value::as_str)
                    .map(|script| !script.trim().is_empty())
                    .unwrap_or(false);
                if has_test {
                    return Some(Detected {
                        runner: "npm",
                        command: "npm test".to_string(),
                        cwd: relative,
                    });
                }
            }
        }
    }
    if dir.join("pyproject.toml").is_file()
        || dir.join("pytest.ini").is_file()
        || dir.join("setup.cfg").is_file()
        || dir.join("tox.ini").is_file()
        || dir.join("tests").is_dir()
        || has_python_tests(dir)
    {
        let pytest_configured = dir.join("pytest.ini").is_file()
            || std::fs::read_to_string(dir.join("pyproject.toml"))
                .map(|text| text.contains("[tool.pytest"))
                .unwrap_or(false)
            || std::fs::read_to_string(dir.join("setup.cfg"))
                .map(|text| text.contains("[tool:pytest]"))
                .unwrap_or(false);
        let command = if pytest_configured {
            "python -m pytest".to_string()
        } else if dir.join("tests").is_dir() {
            "python -m unittest discover -s tests -v".to_string()
        } else {
            "python -m unittest discover -v".to_string()
        };
        return Some(Detected {
            runner: if pytest_configured { "pytest" } else { "unittest" },
            command,
            cwd: relative,
        });
    }
    None
}

fn has_python_tests(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name().to_string_lossy().to_string();
        entry.path().is_file()
            && name.ends_with(".py")
            && (name.starts_with("test_") || name.ends_with("_test.py"))
    })
}

fn relative_cwd(workspace: &Path, dir: &Path) -> String {
    let relative = dir.strip_prefix(workspace).unwrap_or(Path::new(""));
    let text = relative.to_string_lossy().replace('\\', "/");
    if text == "." {
        String::new()
    } else {
        text
    }
}

fn display(workspace: &Path, folder: &Path) -> String {
    let relative = relative_cwd(workspace, folder);
    if relative.is_empty() {
        ".".to_string()
    } else {
        relative
    }
}

struct Report {
    headline: String,
    body: String,
}

/// Pull the counts out of the runner's own summary, so the model sees "12
/// passed, 2 failed" before the 8,000-character preview is cut.
fn summarize(detected: &Detected, content: &str) -> Report {
    let exit = content
        .lines()
        .rev()
        .find_map(|line| {
            let line = line.trim();
            let rest = line.strip_prefix("[exit code ")?;
            rest.strip_suffix(']')?.trim().parse::<i32>().ok()
        });
    let code = exit.unwrap_or(0);
    let mut counts: Vec<String> = Vec::new();
    match detected.runner {
        "cargo" => {
            let mut passed = 0usize;
            let mut failed = 0usize;
            for line in content.lines() {
                if let Some(rest) = line.split("test result:").nth(1) {
                    for part in rest.split('.').skip(1) {
                        let part = part.trim();
                        let mut words = part.split_whitespace();
                        if let (Some(number), Some(word)) = (words.next(), words.next()) {
                            if let Ok(value) = number.parse::<usize>() {
                                match word {
                                    "passed" => passed += value,
                                    "failed" => failed += value,
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
            if passed + failed > 0 {
                counts.push(format!("{passed} passed"));
                counts.push(format!("{failed} failed"));
            }
        }
        "unittest" => {
            for line in content.lines() {
                let line = line.trim();
                if let Some(rest) = line.strip_prefix("Ran ") {
                    if let Some(number) = rest.split_whitespace().next() {
                        counts.push(format!("{number} tests ran"));
                    }
                }
                if line.starts_with("OK") {
                    counts.push(line.to_string());
                } else if line.starts_with("FAILED") {
                    counts.push(line.to_string());
                }
            }
        }
        "pytest" => {
            for line in content.lines().rev() {
                let line = line.trim();
                if line.contains(" passed") || line.contains(" failed") || line.contains(" error") {
                    counts.push(line.trim_matches('=').trim().to_string());
                    break;
                }
            }
        }
        _ => {}
    }
    let headline = if code == 0 {
        if counts.is_empty() {
            "passed".to_string()
        } else {
            format!("exit code 0 ({})", counts.join(", "))
        }
    } else if counts.is_empty() {
        format!("exit code {code}")
    } else {
        format!("exit code {code} ({})", counts.join(", "))
    };
    let body = format!(
        "Test report: `{}` in {} -> {}",
        detected.command,
        if detected.cwd.is_empty() { "." } else { detected.cwd.as_str() },
        headline
    );
    Report { headline, body }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::config::ReasoningEffort;
    use std::path::PathBuf;
    use tokio_util::sync::CancellationToken;

    fn fresh(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "jynuu-tests-{tag}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn detection_follows_the_manifest() {
        let root = fresh("detect-cargo");
        std::fs::write(root.join("Cargo.toml"), "[package]\nname = \"x\"\n").unwrap();
        let found = detect(&root, &root).unwrap();
        assert_eq!(found.runner, "cargo");
        assert_eq!(found.command, "cargo test");
        assert_eq!(found.cwd, "");
        let _ = std::fs::remove_dir_all(&root);

        let root = fresh("detect-py");
        std::fs::create_dir_all(root.join("tests")).unwrap();
        let found = detect(&root, &root).unwrap();
        assert_eq!(found.runner, "unittest");
        assert_eq!(found.command, "python -m unittest discover -s tests -v");
        let _ = std::fs::remove_dir_all(&root);

        let root = fresh("detect-pytest");
        std::fs::write(root.join("pytest.ini"), "[pytest]\n").unwrap();
        let found = detect(&root, &root).unwrap();
        assert_eq!(found.runner, "pytest");
        assert_eq!(found.command, "python -m pytest");
        let _ = std::fs::remove_dir_all(&root);

        let root = fresh("detect-npm");
        std::fs::write(
            root.join("package.json"),
            r#"{"scripts": {"test": "node --test"}}"#,
        )
        .unwrap();
        let found = detect(&root, &root).unwrap();
        assert_eq!(found.runner, "npm");
        assert_eq!(found.command, "npm test");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_single_subfolder_project_is_found_and_two_are_ambiguous() {
        let root = fresh("detect-sub");
        let app = root.join("invoice-desk");
        std::fs::create_dir_all(app.join("tests")).unwrap();
        let found = detect(&root, &root).unwrap();
        assert_eq!(found.runner, "unittest");
        assert_eq!(found.cwd, "invoice-desk");

        let other = root.join("calculator");
        std::fs::create_dir_all(other.join("tests")).unwrap();
        let error = detect(&root, &root).unwrap_err();
        assert!(error.contains("several projects"), "{error}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_workspace_with_no_tests_says_what_was_looked_for() {
        let root = fresh("detect-none");
        let error = detect(&root, &root).unwrap_err();
        assert!(error.contains("no test runner found"), "{error}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_report_names_the_command_exit_code_and_counts() {
        let detected = Detected {
            runner: "unittest",
            command: "python -m unittest discover -s tests -v".to_string(),
            cwd: "invoice-desk".to_string(),
        };
        let output = "Ran 12 tests in 0.120s\n\nFAILED (failures=2, errors=1)\n\n[exit code 1]";
        let report = summarize(&detected, output);
        assert!(report.body.contains("python -m unittest"), "{}", report.body);
        assert!(report.body.contains("exit code 1"), "{}", report.body);
        assert!(report.body.contains("12 tests ran"), "{}", report.body);
        assert!(report.body.contains("FAILED"), "{}", report.body);
    }

    #[tokio::test]
    async fn run_tests_executes_a_real_project_and_reports_the_counts() {
        let root = fresh("run-py");
        std::fs::create_dir_all(root.join("tests")).unwrap();
        std::fs::write(
            root.join("tests/test_math.py"),
            "import unittest\n\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(1 + 1, 2)\n",
        )
        .unwrap();
        let ctx = ToolContext {
            workspace: root.clone(),
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: ReasoningEffort::default(),
            background: crate::background::BackgroundCommands::new(),
            session_id: None,
            cancel: CancellationToken::new(),
            transport: None,
        };
        let output = RunTests
            .execute(&ctx, json!({}))
            .await
            .expect("the detected test command runs");
        assert!(output.summary.contains("Ran 1 test") || output.summary.contains("1 test"), "{}", output.summary);
        assert!(output.content.contains("OK"), "{}", output.content);
        let _ = std::fs::remove_dir_all(&root);
    }
}
