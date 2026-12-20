//! The sink that turns a turn into a durable record.
//!
//! The agent already reports everything it does on the socket: the plan when it
//! is drafted, each step as it completes, the turn as it ends. This wraps that
//! stream and writes the same facts into a task, so the work exists as something
//! that can be inspected, paused and resumed - rather than as a transcript that
//! only means anything to the model that wrote it.
//!
//! It is a *listener*, not a controller. It never decides what runs, never
//! reorders a step and never answers an approval. The only thing it can do is
//! write down what the turn said, which is why it can be bolted onto the socket
//! without changing how a turn behaves.
//!
//! Two consequences worth naming:
//!
//! * A task appears the moment the plan does, before the first step runs. A turn
//!   that dies on step three leaves a task that says one and two are done.
//! * The task's status is derived from its jobs, not from the turn's prose. A
//!   turn that says "all done" over a failed step produces a failed task, because
//!   the failure is the fact and the sentence is not.

use crate::state::HubSink;
use jynuu_agent::task::TaskService;
use jynuu_agent::EventSink;
use jynuu_protocol::ServerEvent;
use std::sync::{Arc, Mutex};

pub struct TaskRecorder {
    inner: Arc<HubSink>,
    tasks: Arc<TaskService>,
    session: String,
    request: String,
    /// The task this turn created, once its plan arrived.
    task: Mutex<Option<String>>,
}

impl TaskRecorder {
    pub fn new(
        inner: Arc<HubSink>,
        tasks: Arc<TaskService>,
        session: String,
        request: String,
    ) -> Self {
        Self { inner, tasks, session, request, task: Mutex::new(None) }
    }

    fn task_id(&self) -> Option<String> {
        self.task.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone()
    }
}

impl EventSink for TaskRecorder {
    fn emit(&self, event: ServerEvent) {
        match &event {
            ServerEvent::AgentPlanUpdate { plan, .. } => {
                let mut slot =
                    self.task.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                // The plan is announced more than once - once per revision - and
                // a second announcement is the same task with more jobs, not a
                // second task.
                match slot.as_deref() {
                    Some(id) => {
                        let id = id.to_string();
                        drop(slot);
                        self.tasks.adopt_plan(&id, plan);
                    }
                    None => {
                        if let Some(id) =
                            self.tasks.record_plan(&self.session, &self.request, plan)
                        {
                            *slot = Some(id);
                        }
                    }
                }
            }
            ServerEvent::ProgressStepComplete { step: Some(step), .. } => {
                if let Some(id) = self.task_id() {
                    self.tasks.record_step(&id, *step, Some(true));
                }
            }
            ServerEvent::MessageComplete { .. } | ServerEvent::AgentComplete { .. } => {
                if let Some(id) = self.task_id() {
                    self.tasks.settle(&id);
                }
            }
            _ => {}
        }
        // Last, so the window never sees a task state older than the event that
        // caused it.
        self.inner.emit(event);
    }
}
