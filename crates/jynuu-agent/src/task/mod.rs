//! Durable tasks: work that outlives a turn, a process and a window.
//!
//! The app already had a *run* - what one turn did, keyed by the plan that turn
//! wrote, resumable by re-planning. It did not have a *task*: the unit the user
//! asked for, which must survive a re-plan without losing the identity of the
//! work, and which may hold hundreds of jobs that depend on each other.
//!
//! ```text
//! conversation
//!   └── task            durable, has requirements, a budget and an outcome
//!         └── job       one executable operation, with an id that never changes
//!               └── claim   the paths it touches while it runs
//! ```
//!
//! The three layers of execution stay apart, and the separation is the design:
//!
//! * [`model`] - what a task and a job are, and which moves are legal;
//! * [`graph`] - which job may run, given its dependencies;
//! * [`scheduler`] - when it runs, how many run at once, and what happens when
//!   one does not come back;
//! * [`claims`] - what a running job holds, so two writes cannot overlap;
//! * [`store`] - what survives the process;
//! * [`recovery`] - what a crash left behind and what may be done about it;
//! * [`manager`] - the one owner, and the adapter that runs a job through the
//!   real tool registry.
//!
//! Two things are deliberately *not* here. The model is not here: it proposes
//! jobs through the agent, and nothing in this module can be reached from a
//! prompt. And a second inference engine is not here: a job whose tool decodes
//! takes the `Inference` claim, which serializes it against every other one,
//! because this app runs one model at a time and two jobs decoding at once would
//! halve the speed of both.
//!
//! What this module promises, and what it does not:
//!
//! * **Promised** - every job has a durable record, a job that is repeated is
//!   repeated only after its operation was classified as safe to repeat, and an
//!   operation whose outcome is unknown is reported as unknown rather than
//!   guessed at.
//! * **Not promised** - exactly-once execution. No local tool can offer it, and
//!   a design that claims it is a design that will silently duplicate a side
//!   effect. The honest maximum is a durable record, a probe, and a person asked
//!   when the probe cannot answer.

pub mod claims;
pub mod graph;
pub mod manager;
pub mod model;
pub mod recovery;
pub mod scheduler;
pub mod service;
pub mod store;

pub use claims::{Claim, ClaimTable, Conflict};
pub use graph::{Graph, GraphError};
pub use manager::{run_task_segment, RegistryExecutor, TaskManager};
pub use model::{
    Idempotency, Job, JobStatus, Requirement, Task, TaskBudget, TaskSpend, TaskSpent, TaskStatus,
    TransitionError,
};
pub use recovery::{Action, RecoveryReport};
pub use scheduler::{
    run_segment, JobExecutor, JobOutcome, SchedulerConfig, SegmentReport, StopReason,
};
pub use service::{view, Notify, TaskService};
