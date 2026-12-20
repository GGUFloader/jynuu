//! Port of OpenCode `skill/instructions.ts`: the `<available_skills>`
//! guidance text and the delta update rendered when the available skills
//! change.
//!
//! OpenCode filters by the session's permission policy before building the
//! summary list; this app has no permission-policy layer, so `summaries`
//! only applies the description/`autoinvoke` filters and callers filter
//! denied skills themselves.

use super::skill::SkillInfo;

pub const GUIDANCE_KEY: &str = "core/skill-guidance";

pub const REPLACED_TEXT: &str =
    "The available skills have changed. This list supersedes the previous available skills list.";
pub const ADDED_TEXT: &str = "New skills are available in addition to those previously listed:";
pub const CHANGED_TEXT: &str =
    "The following skills have changed. Each entry replaces the previously listed skill with the same ID:";
pub const REMOVED_TEXT: &str =
    "Skill guidance is no longer available. Do not use any previously listed skill.";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillSummary {
    pub id: String,
    pub name: String,
    pub description: String,
}

/// The skills advertised to the model: described, not `autoinvoke: false`,
/// sorted by ID.
pub fn summaries(skills: &[SkillInfo]) -> Vec<SkillSummary> {
    let mut available: Vec<SkillSummary> = skills
        .iter()
        .filter_map(|skill| {
            if skill.autoinvoke == Some(false) {
                return None;
            }
            let description = skill.description.clone()?;
            Some(SkillSummary { id: skill.id.clone(), name: skill.name.clone(), description })
        })
        .collect();
    available.sort_by(|left, right| left.id.cmp(&right.id));
    available
}

fn entries(skills: &[SkillSummary]) -> Vec<String> {
    let mut lines = Vec::new();
    for skill in skills {
        lines.push("  <skill>".to_string());
        lines.push(format!("    <id>{}</id>", skill.id));
        lines.push(format!("    <name>{}</name>", skill.name));
        lines.push(format!("    <description>{}</description>", skill.description));
        lines.push("  </skill>".to_string());
    }
    lines
}

/// `render`: the complete guidance block for a set of skills.
pub fn render(skills: &[SkillSummary]) -> String {
    let mut lines = vec![
        "Skills provide specialized instructions and workflows for specific tasks.".to_string(),
        "Use the skill tool to load a skill when a task matches its description.".to_string(),
        "The user may also invoke a skill directly. When that happens, its instructions appear in the conversation as a <skill_content> block, the same shape the skill tool returns. A skill that is already present this way does not need to be invoked again.".to_string(),
    ];
    if skills.is_empty() {
        lines.push("No skills are currently available.".to_string());
    } else {
        lines.push("<available_skills>".to_string());
        lines.extend(entries(skills));
        lines.push("</available_skills>".to_string());
    }
    lines.join("\n")
}

/// The initial guidance text: empty when no skill is available (the source is
/// `removed`).
pub fn initial(skills: &[SkillSummary]) -> String {
    if skills.is_empty() {
        String::new()
    } else {
        render(skills)
    }
}

/// The guidance text when no skill is available at all (the source is
/// `removed`).
pub fn removed() -> &'static str {
    REMOVED_TEXT
}

struct SkillDiff<'a> {
    added: Vec<&'a SkillSummary>,
    removed: Vec<&'a SkillSummary>,
    changed: Vec<&'a SkillSummary>,
}

fn diff_by_key<'a>(previous: &'a [SkillSummary], current: &'a [SkillSummary]) -> SkillDiff<'a> {
    let added = current
        .iter()
        .filter(|skill| !previous.iter().any(|before| before.id == skill.id))
        .collect();
    let removed = previous
        .iter()
        .filter(|skill| !current.iter().any(|after| after.id == skill.id))
        .collect();
    let changed = current
        .iter()
        .filter(|skill| {
            previous.iter().any(|before| {
                before.id == skill.id && (before.name != skill.name || before.description != skill.description)
            })
        })
        .collect();
    SkillDiff { added, removed, changed }
}

/// `Instructions.listUpdate` for the skill guidance source: added, changed
/// and removed entries as deltas, or the full list restated when nothing
/// differs.
pub fn update(previous: &[SkillSummary], current: &[SkillSummary]) -> String {
    let diff = diff_by_key(previous, current);
    if diff.added.is_empty() && diff.changed.is_empty() && diff.removed.is_empty() {
        return format!("{REPLACED_TEXT}\n{}", render(current));
    }
    let mut lines: Vec<String> = Vec::new();
    if !diff.added.is_empty() {
        lines.push(ADDED_TEXT.to_string());
        let added: Vec<SkillSummary> = diff.added.iter().map(|skill| (*skill).clone()).collect();
        lines.extend(entries(&added));
    }
    if !diff.changed.is_empty() {
        lines.push(CHANGED_TEXT.to_string());
        let changed: Vec<SkillSummary> = diff.changed.iter().map(|skill| (*skill).clone()).collect();
        lines.extend(entries(&changed));
    }
    if !diff.removed.is_empty() {
        let ids: Vec<&str> = diff.removed.iter().map(|skill| skill.id.as_str()).collect();
        lines.push(format!(
            "The following skill IDs are no longer available and must not be used: {}.",
            ids.join(", ")
        ));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(id: &str, name: &str, description: Option<&str>) -> SkillInfo {
        SkillInfo {
            id: id.to_string(),
            name: name.to_string(),
            description: description.map(str::to_string),
            autoinvoke: None,
            path: format!("/skills/{id}/SKILL.md"),
            content: format!("# {id}"),
        }
    }

    #[test]
    fn renders_described_skills_and_updates_the_complete_available_list() {
        let effect = info("effect", "Effect", Some("Build applications with Effect"));
        let hidden = info("hidden", "Hidden", None);
        let mut manual = info("manual", "Manual", Some("Load only when explicitly selected"));
        manual.autoinvoke = Some(false);
        let skills = vec![hidden, manual, effect.clone()];
        let available = summaries(&skills);
        assert_eq!(available.len(), 1);
        assert_eq!(
            initial(&available),
            [
                "Skills provide specialized instructions and workflows for specific tasks.",
                "Use the skill tool to load a skill when a task matches its description.",
                "The user may also invoke a skill directly. When that happens, its instructions appear in the conversation as a <skill_content> block, the same shape the skill tool returns. A skill that is already present this way does not need to be invoked again.",
                "<available_skills>",
                "  <skill>",
                "    <id>effect</id>",
                "    <name>Effect</name>",
                "    <description>Build applications with Effect</description>",
                "  </skill>",
                "</available_skills>",
            ]
            .join("\n")
        );
        assert_eq!(initial(&[]), "");
        assert_eq!(removed(), REMOVED_TEXT);
        assert_eq!(
            update(&available, &[]),
            "The following skill IDs are no longer available and must not be used: effect."
        );
        assert_eq!(
            render(&[]),
            [
                "Skills provide specialized instructions and workflows for specific tasks.",
                "Use the skill tool to load a skill when a task matches its description.",
                "The user may also invoke a skill directly. When that happens, its instructions appear in the conversation as a <skill_content> block, the same shape the skill tool returns. A skill that is already present this way does not need to be invoked again.",
                "No skills are currently available.",
            ]
            .join("\n")
        );
    }

    #[test]
    fn announces_added_and_removed_skills_as_deltas_without_restating_the_list() {
        let effect = info("effect", "Effect", Some("Build applications with Effect"));
        let debugging = info("debugging", "Debugging", Some("Diagnose hard bugs"));
        let first = summaries(std::slice::from_ref(&effect));
        let both = summaries(&[effect.clone(), debugging.clone()]);
        let added = update(&first, &both);
        assert_eq!(
            added,
            [
                "New skills are available in addition to those previously listed:",
                "  <skill>",
                "    <id>debugging</id>",
                "    <name>Debugging</name>",
                "    <description>Diagnose hard bugs</description>",
                "  </skill>",
            ]
            .join("\n")
        );
        let removed = update(&both, &summaries(&[debugging]));
        assert_eq!(
            removed,
            "The following skill IDs are no longer available and must not be used: effect."
        );
    }

    #[test]
    fn renders_only_the_changed_skill_when_a_description_changes() {
        let effect = info("effect", "Effect", Some("Build applications with Effect"));
        let before = summaries(std::slice::from_ref(&effect));
        let after = summaries(&[info("effect", "Effect", Some("Build applications with Effect v4"))]);
        assert_eq!(
            update(&before, &after),
            [
                "The following skills have changed. Each entry replaces the previously listed skill with the same ID:",
                "  <skill>",
                "    <id>effect</id>",
                "    <name>Effect</name>",
                "    <description>Build applications with Effect v4</description>",
                "  </skill>",
            ]
            .join("\n")
        );
        assert_eq!(
            update(&before, &before),
            format!("{REPLACED_TEXT}\n{}", render(&before))
        );
    }

    #[test]
    fn sorts_available_skills_by_id() {
        let available = summaries(&[
            info("zeta", "Zeta", Some("z")),
            info("alpha", "Alpha", Some("a")),
            info("team:review", "Review", Some("r")),
        ]);
        let ids: Vec<&str> = available.iter().map(|skill| skill.id.as_str()).collect();
        assert_eq!(ids, vec!["alpha", "team:review", "zeta"]);
    }
}
