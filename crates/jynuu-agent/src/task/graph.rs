//! The dependency graph: which job may run, and why not.
//!
//! The plan is a tree - a task contains steps - and a tree is the right shape
//! for *what the work is*. It is the wrong shape for *when the work may run*:
//! a tree has no edge between two steps of different tasks that touch the same
//! file, and it makes display order look like an order of execution. The graph
//! is the second structure, built from the jobs, and it is the only thing the
//! scheduler consults.
//!
//! Three rules, and they are the whole module:
//!
//! 1. A job runs only when every dependency has **succeeded**. Not "settled":
//!    a dependency that failed, was skipped or was cancelled leaves the job
//!    unearned, and running it anyway is how a report gets built from an
//!    invoice that was never read.
//! 2. A cycle is refused when it is created, not discovered when it deadlocks.
//! 3. A job blocked by a dead dependency becomes `Skipped` with a reason, so a
//!    reader is told why rather than watching it wait forever.

use super::model::{Job, JobStatus};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Why a graph cannot be executed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    /// A dependency names a job that is not in the task.
    UnknownDependency { job: String, dependency: String },
    /// The edges form a cycle. Named by the jobs on it, in order.
    Cycle(Vec<String>),
    /// The job is not in the graph.
    UnknownJob(String),
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownDependency { job, dependency } => write!(
                formatter,
                "job {job} depends on {dependency}, which is not in this task"
            ),
            Self::Cycle(path) => write!(formatter, "the jobs form a cycle: {}", path.join(" -> ")),
            Self::UnknownJob(id) => write!(formatter, "job {id} is not in this task"),
        }
    }
}

impl std::error::Error for GraphError {}

/// A read-only view of the edges. Built from a job list, cheap, and holding no
/// borrow of the statuses: a caller that changes a status rebuilds or asks
/// again, because a cached answer to "what is ready" is a stale answer.
pub struct Graph<'a> {
    jobs: &'a [Job],
    index: BTreeMap<&'a str, usize>,
}

impl<'a> Graph<'a> {
    pub fn new(jobs: &'a [Job]) -> Self {
        let index = jobs
            .iter()
            .enumerate()
            .map(|(position, job)| (job.id.as_str(), position))
            .collect();
        Self { jobs, index }
    }

    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// Check the edges: every dependency exists, and there is no cycle.
    ///
    /// Called when jobs are added and before a segment starts. A graph that is
    /// only validated on the happy path is a graph that deadlocks on the other
    /// one, and a deadlock in a scheduler is indistinguishable from a slow
    /// model.
    pub fn validate(&self) -> Result<(), GraphError> {
        for job in self.jobs {
            for dependency in &job.depends_on {
                if !self.index.contains_key(dependency.as_str()) {
                    return Err(GraphError::UnknownDependency {
                        job: job.id.clone(),
                        dependency: dependency.clone(),
                    });
                }
            }
        }
        if let Some(path) = self.find_cycle() {
            return Err(GraphError::Cycle(path));
        }
        Ok(())
    }

    /// Depth-first search for a back edge, returning the cycle it closed.
    ///
    /// Iterative rather than recursive: a task may hold hundreds of jobs, and
    /// the depth of the recursion is the length of the chain - which is exactly
    /// the number a long task grows.
    fn find_cycle(&self) -> Option<Vec<String>> {
        #[derive(Clone, Copy, PartialEq)]
        enum Mark {
            White,
            Grey,
            Black,
        }
        let mut marks = vec![Mark::White; self.jobs.len()];
        for start in 0..self.jobs.len() {
            if marks[start] != Mark::White {
                continue;
            }
            let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
            let mut trail: Vec<usize> = vec![start];
            marks[start] = Mark::Grey;
            while let Some((node, edge)) = stack.pop() {
                if edge < self.jobs[node].depends_on.len() {
                    stack.push((node, edge + 1));
                    let dependency = &self.jobs[node].depends_on[edge];
                    let Some(&next) = self.index.get(dependency.as_str()) else {
                        continue;
                    };
                    match marks[next] {
                        Mark::Grey => {
                            let from = trail.iter().position(|&item| item == next).unwrap_or(0);
                            let mut path: Vec<String> = trail[from..]
                                .iter()
                                .map(|&item| self.jobs[item].id.clone())
                                .collect();
                            path.push(self.jobs[next].id.clone());
                            return Some(path);
                        }
                        Mark::White => {
                            marks[next] = Mark::Grey;
                            trail.push(next);
                            stack.push((next, 0));
                        }
                        Mark::Black => {}
                    }
                } else {
                    marks[node] = Mark::Black;
                    trail.pop();
                }
            }
        }
        None
    }

    /// Whether every dependency of this job has succeeded.
    pub fn dependencies_met(&self, job: &Job) -> bool {
        job.depends_on.iter().all(|dependency| {
            self.index
                .get(dependency.as_str())
                .map(|&position| self.jobs[position].status == JobStatus::Succeeded)
                .unwrap_or(false)
        })
    }

    /// Whether some dependency of this job has died - failed, skipped or was
    /// cancelled - so the job can never be earned.
    pub fn dependency_dead(&self, job: &Job) -> Option<(&'static str, String)> {
        for dependency in &job.depends_on {
            let Some(&position) = self.index.get(dependency.as_str()) else {
                return Some(("missing", dependency.clone()));
            };
            let status = self.jobs[position].status;
            if matches!(
                status,
                JobStatus::Failed | JobStatus::Skipped | JobStatus::Cancelled
            ) {
                return Some((status.as_str(), dependency.clone()));
            }
        }
        None
    }

    /// The jobs that could run now, in the order the scheduler should try them.
    ///
    /// Sorted by priority first and by insertion second, so the order is a
    /// decision rather than a hash-map accident. A job is a candidate when it is
    /// `Queued`, `Blocked` or `Retrying` and every dependency has succeeded;
    /// everything else is either already running, waiting for a person, or
    /// settled.
    pub fn ready(&self) -> Vec<&'a Job> {
        let mut ready: Vec<&Job> = self
            .jobs
            .iter()
            .filter(|job| {
                matches!(
                    job.status,
                    JobStatus::Queued | JobStatus::Blocked | JobStatus::Retrying
                ) && self.dependencies_met(job)
            })
            .collect();
        ready.sort_by(|left, right| {
            right
                .priority
                .cmp(&left.priority)
                .then_with(|| left.id.cmp(&right.id))
        });
        ready
    }

    /// The jobs that are waiting on a dependency, for the UI's "why is this not
    /// running" line.
    pub fn waiting_on(&self, job: &Job) -> Vec<String> {
        job.depends_on
            .iter()
            .filter(|dependency| {
                self.index
                    .get(dependency.as_str())
                    .map(|&position| self.jobs[position].status != JobStatus::Succeeded)
                    .unwrap_or(true)
            })
            .cloned()
            .collect()
    }

    /// Every job that names `id` as a dependency.
    pub fn dependents(&self, id: &str) -> Vec<&'a Job> {
        self.jobs
            .iter()
            .filter(|job| job.depends_on.iter().any(|dependency| dependency == id))
            .collect()
    }

    /// The order a task's jobs would run in if nothing ran concurrently.
    ///
    /// Not what the scheduler uses - it uses `ready` - but the report and the UI
    /// need a stable order that respects the edges, and a topological sort is
    /// the honest one. Jobs that are not connected keep their insertion order.
    pub fn order(&self) -> Vec<&'a Job> {
        let mut indegree: BTreeMap<&str, usize> = self
            .jobs
            .iter()
            .map(|job| (job.id.as_str(), job.depends_on.len()))
            .collect();
        let mut queue: VecDeque<&str> = self
            .jobs
            .iter()
            .filter(|job| job.depends_on.is_empty())
            .map(|job| job.id.as_str())
            .collect();
        let mut out: Vec<&Job> = Vec::with_capacity(self.jobs.len());
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        while let Some(id) = queue.pop_front() {
            if !seen.insert(id) {
                continue;
            }
            let Some(&position) = self.index.get(id) else { continue };
            out.push(&self.jobs[position]);
            for dependent in self.dependents(id) {
                if let Some(count) = indegree.get_mut(dependent.id.as_str()) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        queue.push_back(dependent.id.as_str());
                    }
                }
            }
        }
        // A cycle would leave jobs out. Append them rather than hide them: a
        // report that silently drops work is worse than one that shows it out
        // of order, and `validate` is what refuses the cycle in the first place.
        for job in self.jobs {
            if !seen.contains(job.id.as_str()) {
                out.push(job);
            }
        }
        out
    }
}

/// Settle every job that can never run, and say why.
///
/// Returns the ids it retired. Called at the start of every scheduling round
/// and after every completion, because a job whose dependency just failed has
/// to become `Skipped` *now* - waiting for the next round would let the
/// scheduler report "nothing is ready" as if the task were merely slow.
pub fn propagate_blocked(jobs: &mut [Job]) -> Vec<(String, String)> {
    let mut retired: Vec<(String, String)> = Vec::new();
    // One pass is not enough: a chain of five dependents needs five passes, and
    // a bounded loop is cheaper than a fixed point that might not terminate.
    for _ in 0..=jobs.len() {
        let mut changed = false;
        let dead: Vec<(String, &'static str, String)> = {
            let graph = Graph::new(jobs);
            jobs.iter()
                .filter(|job| {
                    matches!(job.status, JobStatus::Blocked | JobStatus::Queued | JobStatus::Retrying)
                })
                .filter_map(|job| {
                    graph
                        .dependency_dead(job)
                        .map(|(kind, dependency)| (job.id.clone(), kind, dependency))
                })
                .collect()
        };
        for (id, kind, dependency) in dead {
            if let Some(job) = jobs.iter_mut().find(|job| job.id == id) {
                if job.advance(JobStatus::Skipped).is_err() {
                    continue;
                }
                let reason = format!("a dependency ({dependency}) {kind}");
                job.skipped_reason = Some(reason.clone());
                retired.push((id, reason));
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    retired
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::model::Job;
    use serde_json::json;

    fn job(id: &str, deps: &[&str]) -> Job {
        let mut job = Job::new("t", id);
        job.id = id.to_string();
        job.signature = format!("sig:{id}");
        job.status = if deps.is_empty() { JobStatus::Queued } else { JobStatus::Blocked };
        job.depends_on = deps.iter().map(|dep| (*dep).to_string()).collect();
        job
    }

    fn read(id: &str, path: &str) -> Job {
        let mut job = Job::call("t", "read", json!({"path": path}), id);
        job.id = id.to_string();
        job
    }

    #[test]
    fn a_chain_runs_in_order() {
        let jobs = vec![job("a", &[]), job("b", &["a"]), job("c", &["b"])];
        let graph = Graph::new(&jobs);
        graph.validate().unwrap();
        let ready: Vec<&str> = graph.ready().iter().map(|job| job.id.as_str()).collect();
        assert_eq!(ready, vec!["a"], "only the head of the chain is ready");
        let order: Vec<&str> = graph.order().iter().map(|job| job.id.as_str()).collect();
        assert_eq!(order, vec!["a", "b", "c"]);
    }

    #[test]
    fn independent_jobs_are_all_ready_at_once() {
        let jobs = vec![read("a", "a.md"), read("b", "b.md"), read("c", "c.md")];
        let graph = Graph::new(&jobs);
        assert_eq!(graph.ready().len(), 3);
    }

    #[test]
    fn a_dependency_that_failed_leaves_the_dependent_unearned() {
        let mut jobs = vec![job("a", &[]), job("b", &["a"])];
        jobs[0].status = JobStatus::Failed;
        let graph = Graph::new(&jobs);
        assert!(graph.ready().is_empty(), "b must not run on a failed a");
        assert_eq!(graph.dependency_dead(&jobs[1]).map(|(kind, _)| kind), Some("failed"));
    }

    #[test]
    fn a_failed_dependency_skips_the_chain_and_says_why() {
        let mut jobs = vec![job("a", &[]), job("b", &["a"]), job("c", &["b"])];
        jobs[0].status = JobStatus::Failed;
        let retired = propagate_blocked(&mut jobs);
        assert_eq!(retired.len(), 2, "the whole chain is retired, not just the first");
        assert_eq!(jobs[1].status, JobStatus::Skipped);
        assert_eq!(jobs[2].status, JobStatus::Skipped);
        assert!(jobs[1].skipped_reason.as_deref().unwrap_or_default().contains("failed"));
        assert!(jobs[2].skipped_reason.as_deref().unwrap_or_default().contains("skipped"));
    }

    #[test]
    fn a_cycle_is_refused_when_it_is_checked() {
        let jobs = vec![job("a", &["c"]), job("b", &["a"]), job("c", &["b"])];
        let graph = Graph::new(&jobs);
        match graph.validate() {
            Err(GraphError::Cycle(path)) => {
                assert!(path.len() >= 4, "the cycle names its jobs: {path:?}");
                assert_eq!(path.first(), path.last(), "and closes on itself");
            }
            other => panic!("expected a cycle, got {other:?}"),
        }
    }

    #[test]
    fn a_self_dependency_is_a_cycle() {
        let jobs = vec![job("a", &["a"])];
        assert!(matches!(Graph::new(&jobs).validate(), Err(GraphError::Cycle(_))));
    }

    #[test]
    fn a_dependency_that_does_not_exist_is_refused() {
        let jobs = vec![job("a", &["ghost"])];
        assert!(matches!(
            Graph::new(&jobs).validate(),
            Err(GraphError::UnknownDependency { .. })
        ));
    }

    /// A dependency that succeeded makes the next one ready - that is the only
    /// status that earns it.
    #[test]
    fn only_success_earns_the_next_job() {
        let mut jobs = vec![job("a", &[]), job("b", &["a"])];
        for status in [JobStatus::Skipped, JobStatus::Cancelled, JobStatus::Interrupted] {
            jobs[0].status = status;
            assert!(Graph::new(&jobs).ready().is_empty(), "{status:?} does not earn b");
        }
        jobs[0].status = JobStatus::Succeeded;
        let ready: Vec<&str> = Graph::new(&jobs).ready().iter().map(|job| job.id.as_str()).collect();
        assert_eq!(ready, vec!["b"]);
    }

    #[test]
    fn priority_decides_which_ready_job_is_offered_first() {
        let mut low = read("low", "a.md");
        low.priority = 0;
        let mut high = read("high", "b.md");
        high.priority = 5;
        let jobs = vec![low, high];
        let ready: Vec<&str> = Graph::new(&jobs).ready().iter().map(|job| job.id.as_str()).collect();
        assert_eq!(ready, vec!["high", "low"]);
    }

    #[test]
    fn a_running_job_is_not_offered_again() {
        let mut jobs = vec![read("a", "a.md")];
        jobs[0].status = JobStatus::Running;
        assert!(Graph::new(&jobs).ready().is_empty());
    }

    #[test]
    fn the_waiting_dependencies_are_named_for_the_ui() {
        let jobs = vec![job("a", &[]), job("b", &["a"]), job("c", &["a", "b"])];
        let graph = Graph::new(&jobs);
        assert_eq!(graph.waiting_on(&jobs[2]), vec!["a".to_string(), "b".to_string()]);
        assert_eq!(graph.dependents("a").len(), 2);
    }

    /// A graph with a cycle still has to produce an order for the report, and
    /// dropping the jobs on the cycle would hide work rather than show it.
    #[test]
    fn an_order_never_drops_a_job() {
        let jobs = vec![job("a", &["b"]), job("b", &["a"]), job("c", &[])];
        let order = Graph::new(&jobs).order();
        assert_eq!(order.len(), 3);
        assert_eq!(order[0].id, "c", "the free job comes first");
    }
}
