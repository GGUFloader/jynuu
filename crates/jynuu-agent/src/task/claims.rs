//! Resource claims: what a job is about to touch, and what may touch it too.
//!
//! Sequential execution has no such problem. The moment two jobs can run at
//! once, the questions a filesystem never asks start mattering: may these two
//! writes overlap, may this read happen while that write is half-finished, may
//! two shell commands run in one folder.
//!
//! The table is small on purpose. A claim is a *path* (or the whole workspace,
//! or the one inference engine) and a mode, and the conflict rule is three
//! lines. What it is not is advisory: the scheduler acquires a job's claims
//! before it starts and releases them when it ends, however it ends.
//!
//! Two properties are load-bearing:
//!
//! * **Acquisition is all-or-nothing.** A job holding half its claims while it
//!   waits for the rest is a job that can deadlock against another one doing
//!   the same in the opposite order. Either every claim is granted or none is.
//! * **Paths are resolved before they are claimed.** A claim keyed on the
//!   model's own string is a claim that a `../` or a symlink walks straight
//!   past. `claims_for` goes through `tools::sandbox`, so the key is the path
//!   the tool will actually open.
//!
//! Claims are process-local. They are not persisted, because a claim is a fact
//! about a running worker and nothing survives a process except the work; the
//! recovery path starts from an empty table, which is the correct state after a
//! crash by definition.

use super::model::{overlaps, write_paths, Effect, Job};
use crate::tools::sandbox;
use std::collections::BTreeMap;
use std::path::Path;

/// What one job needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Claim {
    /// Read a path. Other reads of the same path may run at once.
    ReadPath(String),
    /// Write, replace, move, delete. Nothing else may touch the path.
    WritePath(String),
    /// Read anywhere in the workspace: a search, a glob with no fixed root.
    WorkspaceRead,
    /// Run in the workspace: a shell command, a git call, a folder merge. It
    /// is deliberately the most conservative claim available, because a
    /// command's reach is not knowable from its text.
    WorkspaceWrite,
    /// The one inference engine. Serialized by design - this app runs one
    /// model at a time, and two jobs decoding at once is not concurrency, it is
    /// a queue with extra steps and a doubled cache.
    Inference,
}

impl Claim {
    pub fn describe(&self) -> String {
        match self {
            Self::ReadPath(path) => format!("read {path}"),
            Self::WritePath(path) => format!("write {path}"),
            Self::WorkspaceRead => "read the workspace".to_string(),
            Self::WorkspaceWrite => "write the workspace".to_string(),
            Self::Inference => "the model".to_string(),
        }
    }

    /// Whether two claims cannot be held at the same time.
    ///
    /// The rule: two readers coexist, a writer excludes everything that touches
    /// the same path, and the two workspace-wide claims exclude everything at
    /// all. A workspace read still excludes a workspace write - a command can
    /// rewrite the file a search is walking.
    pub fn conflicts_with(&self, other: &Claim) -> bool {
        use Claim::*;
        match (self, other) {
            // The engine is the one resource with a single holder, because this
            // app runs one model at a time. Two decodes would halve the speed
            // of both.
            (Inference, Inference) => true,
            // The engine is not a path: a decode and a write do not collide.
            (Inference, _) | (_, Inference) => false,
            // A workspace write is a shell command or a folder operation: it may
            // touch anything, so it excludes everything.
            (WorkspaceWrite, _) | (_, WorkspaceWrite) => true,
            // Two reads are never a conflict, whether they name a path or walk
            // the tree. `grep` beside a `read` is the ordinary case
            // and making it serialize would remove most of the concurrency.
            (WorkspaceRead, WorkspaceRead) => false,
            (WorkspaceRead, ReadPath(_)) | (ReadPath(_), WorkspaceRead) => false,
            // A walk still conflicts with a write, because the write can change
            // what the walk is halfway through reading.
            (WorkspaceRead, _) | (_, WorkspaceRead) => true,
            (ReadPath(_), ReadPath(_)) => false,
            (ReadPath(left), WritePath(right)) | (WritePath(left), ReadPath(right)) => {
                overlaps(left, right)
            }
            (WritePath(left), WritePath(right)) => overlaps(left, right),
        }
    }
}

/// A claim that could not be granted, and who holds the conflicting one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Conflict {
    pub wanted: Claim,
    pub held_by: String,
    pub held: Claim,
}

impl Conflict {
    pub fn describe(&self) -> String {
        format!(
            "{} is held by another job ({})",
            self.wanted.describe(),
            self.held.describe()
        )
    }
}

#[derive(Debug, Clone)]
struct Held {
    owner: String,
    claim: Claim,
}

/// Who holds what. One table per running task segment.
#[derive(Debug, Default, Clone)]
pub struct ClaimTable {
    held: Vec<Held>,
}

impl ClaimTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Take every claim, or none.
    ///
    /// The all-or-nothing rule is what makes the table deadlock-free: a job
    /// either holds everything it needs or is still queued, so no job can be
    /// waiting for a resource while holding the one another job is waiting for.
    pub fn acquire(&mut self, owner: &str, claims: &[Claim]) -> Result<(), Conflict> {
        // A job re-acquiring what it already holds is not a conflict with
        // itself; it is the same job asking twice.
        for claim in claims {
            for held in &self.held {
                if held.owner == owner {
                    continue;
                }
                if claim.conflicts_with(&held.claim) {
                    return Err(Conflict {
                        wanted: claim.clone(),
                        held_by: held.owner.clone(),
                        held: held.claim.clone(),
                    });
                }
            }
        }
        for claim in claims {
            if self
                .held
                .iter()
                .any(|held| held.owner == owner && held.claim == *claim)
            {
                continue;
            }
            self.held.push(Held { owner: owner.to_string(), claim: claim.clone() });
        }
        Ok(())
    }

    /// Whether the claims could be taken now, without taking them.
    pub fn would_grant(&self, owner: &str, claims: &[Claim]) -> Result<(), Conflict> {
        for claim in claims {
            for held in &self.held {
                if held.owner == owner {
                    continue;
                }
                if claim.conflicts_with(&held.claim) {
                    return Err(Conflict {
                        wanted: claim.clone(),
                        held_by: held.owner.clone(),
                        held: held.claim.clone(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Release everything one job holds. Returns how many claims went.
    ///
    /// Called from a `Drop` guard as well as from the happy path, so a job that
    /// panics, is cancelled or returns an error still gives its claims back.
    pub fn release(&mut self, owner: &str) -> usize {
        let before = self.held.len();
        self.held.retain(|held| held.owner != owner);
        before - self.held.len()
    }

    /// Release every claim whose owner is no longer alive.
    ///
    /// Recovery calls this with the jobs that still exist. In-process it is the
    /// panic path; after a restart the table is empty and this is a no-op, which
    /// is the correct answer - a claim held by a dead process is not held.
    pub fn release_stale(&mut self, live: &[String]) -> usize {
        let before = self.held.len();
        self.held.retain(|held| live.iter().any(|owner| owner == &held.owner));
        before - self.held.len()
    }

    pub fn release_all(&mut self) -> usize {
        let count = self.held.len();
        self.held.clear();
        count
    }

    pub fn holders(&self) -> Vec<(String, String)> {
        self.held
            .iter()
            .map(|held| (held.owner.clone(), held.claim.describe()))
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    pub fn len(&self) -> usize {
        self.held.len()
    }

    /// One line for the UI: who is holding what.
    pub fn summary(&self) -> String {
        if self.held.is_empty() {
            return "nothing claimed".to_string();
        }
        let mut by_owner: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        for held in &self.held {
            by_owner
                .entry(held.owner.as_str())
                .or_default()
                .push(held.claim.describe());
        }
        by_owner
            .into_iter()
            .map(|(owner, claims)| format!("{owner}: {}", claims.join(", ")))
            .collect::<Vec<_>>()
            .join("; ")
    }
}

/// The claims a job needs, resolved against the workspace.
///
/// A path the sandbox refuses is an error rather than a skipped claim: a job
/// that cannot say where it is about to write must not run, and discovering
/// that at execution time is discovering it too late.
pub fn claims_for(job: &Job, workspace: &Path) -> Result<Vec<Claim>, String> {
    let tool = job.tool.as_deref().unwrap_or_default();
    let mut claims: Vec<Claim> = Vec::new();

    for path in write_paths(tool, &job.args) {
        let resolved = sandbox::resolve_workspace(workspace, &path)
            .map_err(|error| format!("{path}: {error}"))?;
        push_unique(&mut claims, Claim::WritePath(key(workspace, &resolved)));
    }

    // A read names a path, or it walks the workspace. `grep` and `glob`
    // are the two that can walk; both accept an optional root.
    let read_path = job
        .args
        .get("path")
        .or_else(|| job.args.get("source"))
        .and_then(|value| value.as_str())
        .filter(|value| !value.trim().is_empty());
    match tool {
        "read" | "list_directory" | "find_in_document" | "open_document" | "read_document"
        | "read_workbook" | "code_outline" => {
            if let Some(path) = read_path {
                let resolved = sandbox::resolve_workspace(workspace, path)
                    .map_err(|error| format!("{path}: {error}"))?;
                push_unique(&mut claims, Claim::ReadPath(key(workspace, &resolved)));
            } else {
                push_unique(&mut claims, Claim::WorkspaceRead);
            }
        }
        "grep" | "glob" | "find_file" | "file_inventory" | "folder_read"
        | "list_backups" => match read_path {
            Some(path) => {
                let resolved = sandbox::resolve_workspace(workspace, path)
                    .map_err(|error| format!("{path}: {error}"))?;
                push_unique(&mut claims, Claim::ReadPath(key(workspace, &resolved)));
            }
            None => push_unique(&mut claims, Claim::WorkspaceRead),
        },
        "shell" | "git" => push_unique(&mut claims, Claim::WorkspaceWrite),
        "merge_folder" | "folder_replace" | "daily_report" => {
            push_unique(&mut claims, Claim::WorkspaceWrite)
        }
        _ => {}
    }

    // A tool that decodes takes the engine. The claim is what serializes
    // inference without a second lock: the scheduler will not start a second
    // job that wants it while the first holds it.
    if matches!(tool, "find_file") || job.effect == Effect::Inference {
        push_unique(&mut claims, Claim::Inference);
    }
    if claims.is_empty() {
        // A tool that names no path at all - a deck builder writing by title -
        // is still work. Treating "no claim" as "no conflict" is how two of them
        // write the same output file, so the default is the conservative one.
        push_unique(&mut claims, Claim::WorkspaceWrite);
    }
    Ok(claims)
}

fn push_unique(claims: &mut Vec<Claim>, claim: Claim) {
    if !claims.contains(&claim) {
        claims.push(claim);
    }
}

/// The key a claim is held under: workspace-relative, forward slashes,
/// lowercased on the platforms whose filesystems are case-insensitive.
fn key(workspace: &Path, resolved: &Path) -> String {
    sandbox::display_path(workspace, resolved)
}

/// A guard that gives the claims back however the job ends.
///
/// The scheduler holds one of these per running job. `Drop` is the only reason
/// it exists: a `?` on a failed await, a cancelled future and a panic all skip
/// the code after them, and every one of those leaves a claim behind if the
/// release is written at the call site instead.
pub struct ClaimGuard<'a> {
    table: &'a mut ClaimTable,
    owner: String,
}

impl<'a> ClaimGuard<'a> {
    pub fn new(table: &'a mut ClaimTable, owner: impl Into<String>) -> Self {
        Self { table, owner: owner.into() }
    }

    /// Take the claims through the guard, so the owner that will give them
    /// back is the owner that took them.
    pub fn acquire(&mut self, claims: &[Claim]) -> Result<(), Conflict> {
        self.table.acquire(&self.owner, claims)
    }

    /// Give the claims back early, and say how many went.
    pub fn release(mut self) -> usize {
        let count = self.table.release(&self.owner);
        // Consumed: the `Drop` below must not double-release, and it cannot
        // anyway - `release` is idempotent - but a guard that is still alive
        // after an explicit release is a guard whose owner might be re-acquired.
        self.owner.clear();
        count
    }
}

impl Drop for ClaimGuard<'_> {
    fn drop(&mut self) {
        if !self.owner.is_empty() {
            self.table.release(&self.owner);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;

    fn workspace() -> PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-claims-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn job(tool: &str, args: serde_json::Value) -> Job {
        Job::call("t", tool, args, "do it")
    }

    #[test]
    fn two_reads_of_the_same_file_coexist() {
        let mut table = ClaimTable::new();
        table
            .acquire("a", &[Claim::ReadPath("notes.md".into())])
            .expect("a read is granted");
        table
            .acquire("b", &[Claim::ReadPath("notes.md".into())])
            .expect("a second read is granted");
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn two_writes_of_the_same_file_never_coexist() {
        let mut table = ClaimTable::new();
        table
            .acquire("a", &[Claim::WritePath("notes.md".into())])
            .expect("the first write is granted");
        let conflict = table
            .acquire("b", &[Claim::WritePath("notes.md".into())])
            .expect_err("the second write must wait");
        assert_eq!(conflict.held_by, "a");
        assert!(conflict.describe().contains("write notes.md"));
    }

    #[test]
    fn a_write_blocks_a_read_of_the_same_path_and_the_reverse() {
        let mut table = ClaimTable::new();
        table.acquire("w", &[Claim::WritePath("a.txt".into())]).unwrap();
        assert!(table.acquire("r", &[Claim::ReadPath("a.txt".into())]).is_err());
        let mut other = ClaimTable::new();
        other.acquire("r", &[Claim::ReadPath("a.txt".into())]).unwrap();
        assert!(other.acquire("w", &[Claim::WritePath("a.txt".into())]).is_err());
    }

    #[test]
    fn a_folder_claim_covers_the_files_inside_it() {
        let mut table = ClaimTable::new();
        table.acquire("folder", &[Claim::WritePath("reports".into())]).unwrap();
        let conflict = table
            .acquire("file", &[Claim::WritePath("reports/q3.md".into())])
            .expect_err("a folder write covers its children");
        assert_eq!(conflict.held_by, "folder");
    }

    #[test]
    fn a_workspace_write_excludes_every_path_but_not_the_engine() {
        let mut table = ClaimTable::new();
        table.acquire("shell", &[Claim::WorkspaceWrite]).unwrap();
        assert!(table.acquire("read", &[Claim::ReadPath("a.txt".into())]).is_err());
        assert!(table.acquire("other", &[Claim::WorkspaceRead]).is_err());
        assert!(
            table.acquire("engine", &[Claim::Inference]).is_ok(),
            "a decode is not a path operation, so a shell command does not block it"
        );
    }

    #[test]
    fn a_workspace_read_still_excludes_a_write() {
        let mut table = ClaimTable::new();
        table.acquire("search", &[Claim::WorkspaceRead]).unwrap();
        assert!(table.acquire("write", &[Claim::WritePath("a.txt".into())]).is_err());
        assert!(
            table.acquire("read", &[Claim::ReadPath("a.txt".into())]).is_ok(),
            "two readers are not a conflict, even when one walks the tree"
        );
    }

    #[test]
    fn inference_is_serialized() {
        let mut table = ClaimTable::new();
        table.acquire("one", &[Claim::Inference]).unwrap();
        assert!(table.acquire("two", &[Claim::Inference]).is_err());
    }

    /// All or nothing: a job that cannot have its second claim must not keep
    /// its first, or two such jobs deadlock.
    #[test]
    fn a_partial_acquire_takes_nothing() {
        let mut table = ClaimTable::new();
        table.acquire("holder", &[Claim::WritePath("b.txt".into())]).unwrap();
        let wanted = [Claim::WritePath("a.txt".into()), Claim::WritePath("b.txt".into())];
        assert!(table.acquire("waiter", &wanted).is_err());
        assert!(
            table.would_grant("waiter", &[Claim::WritePath("a.txt".into())]).is_ok(),
            "the first claim was not taken on the way to failing"
        );
    }

    #[test]
    fn a_released_claim_is_available_again() {
        let mut table = ClaimTable::new();
        table.acquire("a", &[Claim::WritePath("x".into())]).unwrap();
        assert_eq!(table.release("a"), 1);
        assert!(table.acquire("b", &[Claim::WritePath("x".into())]).is_ok());
    }

    /// The reason the guard exists: a `?`, a cancelled future or a panic all
    /// skip the code after them, and every one of those would leave the claim
    /// behind if the release were written at the call site.
    #[test]
    fn a_guard_returns_its_claims_even_when_it_is_dropped() {
        let mut table = ClaimTable::new();
        {
            let mut guard = ClaimGuard::new(&mut table, "job_1");
            guard.acquire(&[Claim::WritePath("x".into())]).unwrap();
            assert_eq!(guard.table.len(), 1);
        }
        assert!(table.is_empty(), "dropping the guard released the claim");
    }

    #[test]
    fn stale_claims_from_dead_workers_are_released() {
        let mut table = ClaimTable::new();
        table.acquire("alive", &[Claim::WritePath("a".into())]).unwrap();
        table.acquire("dead", &[Claim::WritePath("b".into())]).unwrap();
        let released = table.release_stale(&["alive".to_string()]);
        assert_eq!(released, 1);
        assert_eq!(table.holders().len(), 1);
        assert!(table.acquire("new", &[Claim::WritePath("b".into())]).is_ok());
    }

    #[test]
    fn a_job_reads_its_claims_from_its_arguments() {
        let root = workspace();
        let write = job("write", json!({"path": "out/report.md", "content": "x"}));
        let claims = claims_for(&write, &root).unwrap();
        assert_eq!(claims, vec![Claim::WritePath("out/report.md".into())]);

        let read = job("read", json!({"path": "in/notes.md"}));
        assert_eq!(
            claims_for(&read, &root).unwrap(),
            vec![Claim::ReadPath("in/notes.md".into())]
        );

        let command = job("shell", json!({"command": "cargo test"}));
        assert_eq!(claims_for(&command, &root).unwrap(), vec![Claim::WorkspaceWrite]);

        let find = job("find_file", json!({"description": "the invoice"}));
        let claims = claims_for(&find, &root).unwrap();
        assert!(claims.contains(&Claim::Inference), "{claims:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A path the sandbox refuses is refused here, before the job starts.
    #[test]
    fn a_path_outside_the_workspace_is_not_claimable() {
        let root = workspace();
        let escape = job("write", json!({"path": "../secrets.txt", "content": "x"}));
        assert!(claims_for(&escape, &root).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_move_claims_both_ends() {
        let root = workspace();
        let moved = job("move_file", json!({"source": "a.md", "destination": "b.md"}));
        let claims = claims_for(&moved, &root).unwrap();
        assert!(claims.contains(&Claim::WritePath("a.md".into())));
        assert!(claims.contains(&Claim::WritePath("b.md".into())));
        let _ = std::fs::remove_dir_all(&root);
    }
}
