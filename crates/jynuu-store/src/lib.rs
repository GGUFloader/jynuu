//! Conversations, persisted in SQLite.
//!
//! The Python app checkpointed LangGraph state to a `SqliteSaver`. There is no
//! LangGraph in Rust, so the checkpoint is the conversation itself: the reply,
//! the plan as it ended, and the timeline rows. That is exactly what the UI
//! needs to redraw a turn, and it is honest about what survives a restart -
//! the run is not resumable mid-step, and the table does not pretend it is.

use jynuu_core::Result;
use jynuu_protocol::{Plan, SessionSummary, StoredMessage};
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;
use std::sync::Mutex;

pub struct SessionStore {
    connection: Mutex<Connection>,
}

/// One message as a turn replays it: the role and the text, nothing else.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryMessage {
    pub role: String,
    pub content: String,
}

/// One stored exchange, with its id, for a checkpoint's source references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exchange {
    pub id: String,
    pub role: String,
    pub content: String,
}

/// A bounded, ordered page of recent exchanges, oldest first.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExchangePage {
    pub messages: Vec<Exchange>,
    /// Pass this as `before_message_id` to fetch the older page, when one exists.
    pub next_before: Option<String>,
    pub has_more: bool,
    /// The checkpoint coverage cursor applied to this page (empty when none).
    pub covered_through: String,
}

/// A persisted checkpoint and the cursor it covers through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredCheckpoint {
    pub revision: u64,
    pub covered_through: String,
    pub checkpoint_json: String,
    pub updated_at: String,
}

/// One manual memory action recorded against a session entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryRecord {
    pub entry_id: String,
    /// "pin" | "unpin" | "forget" | "supersede"
    pub action: String,
    pub text: String,
    pub source_id: String,
    pub updated_at: String,
}

/// A persisted optional context note, stored apart from the checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredNote {
    pub checkpoint_revision: u64,
    pub note_json: String,
    pub updated_at: String,
}

/// The outcome of a revision-checked checkpoint commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointCommit {
    Committed { revision: u64 },
    /// A newer or equal revision is already stored; the stale write is ignored.
    Stale { current: u64 },
    /// The payload was not valid JSON; nothing was written.
    Rejected(String),
}

impl SessionStore {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let connection = Connection::open(path)?;
        Self::from_connection(connection)
    }

    pub fn in_memory() -> Result<Self> {
        Self::from_connection(Connection::open_in_memory()?)
    }

    fn from_connection(connection: Connection) -> Result<Self> {
        connection.execute_batch(
            r#"
            PRAGMA journal_mode = WAL;
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                workspace TEXT NOT NULL DEFAULT '',
                mode TEXT NOT NULL DEFAULT 'general',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                plan_json TEXT,
                plan_goal TEXT,
                steps_json TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, created_at);
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            "#,
        )?;
        // Additive, versioned migration. A database written before checkpoints
        // existed keeps every table and row; the new table starts empty, and
        // its columns default to an empty cursor and revision 0.
        let version: i64 = connection.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        if version < 2 {
            connection.execute_batch(
                r#"
                CREATE TABLE IF NOT EXISTS session_checkpoints (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                    revision INTEGER NOT NULL DEFAULT 0,
                    covered_through TEXT NOT NULL DEFAULT '',
                    checkpoint_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                PRAGMA user_version = 2;
                "#,
            )?;
        }
        // Additive, versioned migration: manual memory actions and optional
        // notes live in their own tables, apart from messages and checkpoints.
        // A database written before these existed keeps every row; both tables
        // start empty.
        if version < 3 {
            connection.execute_batch(
                r#"
                CREATE TABLE IF NOT EXISTS session_memory (
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    entry_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    text TEXT NOT NULL DEFAULT '',
                    source_id TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, entry_id)
                );
                CREATE TABLE IF NOT EXISTS session_notes (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                    checkpoint_revision INTEGER NOT NULL DEFAULT 0,
                    note_json TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                PRAGMA user_version = 3;
                "#,
            )?;
        }
        // Additive, versioned migration: a reply that paused at a limit keeps
        // that status on disk, so a reloaded transcript draws the same
        // "paused" tag it drew live. Existing rows are ordinary finished turns.
        if version < 4 {
            connection.execute_batch(
                r#"
                ALTER TABLE messages ADD COLUMN paused INTEGER NOT NULL DEFAULT 0;
                PRAGMA user_version = 4;
                "#,
            )?;
        }
        Ok(Self { connection: Mutex::new(connection) })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.connection
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn create_session(&self, workspace: &str, mode: &str) -> Result<SessionSummary> {
        let now = now();
        let id = format!("ses_{}", uuid::Uuid::new_v4().simple());
        self.lock().execute(
            "INSERT INTO sessions (id, title, workspace, mode, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?5)",
            params![id, "New conversation", workspace, mode, now],
        )?;
        Ok(SessionSummary {
            id,
            title: "New conversation".into(),
            workspace: workspace.into(),
            mode: mode.into(),
            created_at: now.clone(),
            updated_at: now,
        })
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionSummary>> {
        let connection = self.lock();
        let mut statement = connection.prepare(
            "SELECT id, title, workspace, mode, created_at, updated_at
             FROM sessions ORDER BY updated_at DESC",
        )?;
        let rows = statement.query_map([], row_to_session)?;
        let mut sessions = Vec::new();
        for row in rows {
            sessions.push(row?);
        }
        Ok(sessions)
    }

    /// Delete every session that never received a message, and report how many
    /// went.
    ///
    /// A session row is created before the turn that would fill it, so a turn
    /// that never got as far as storing its question - no engine loaded, a
    /// refused model path, a socket that dropped the event - left a row holding
    /// nothing and titled "New conversation". `run_turn` now writes the
    /// question before anything can refuse it; this clears the ones that
    /// predate that, so a real install does not keep showing them.
    ///
    /// An empty session has no messages, no plan and no title, so there is
    /// nothing to lose.
    pub fn delete_empty_sessions(&self) -> Result<usize> {
        let connection = self.lock();
        let deleted = connection.execute(
            "DELETE FROM sessions
             WHERE id NOT IN (SELECT DISTINCT session_id FROM messages)",
            [],
        )?;
        Ok(deleted)
    }

    pub fn get_session(&self, id: &str) -> Result<Option<SessionSummary>> {
        let connection = self.lock();
        let session = connection
            .query_row(
                "SELECT id, title, workspace, mode, created_at, updated_at
                 FROM sessions WHERE id = ?1",
                params![id],
                row_to_session,
            )
            .optional()?;
        Ok(session)
    }

    pub fn delete_session(&self, id: &str) -> Result<bool> {
        let changed = self
            .lock()
            .execute("DELETE FROM sessions WHERE id = ?1", params![id])?;
        Ok(changed > 0)
    }

    pub fn set_mode(&self, id: &str, mode: &str) -> Result<()> {
        self.lock().execute(
            "UPDATE sessions SET mode = ?2, updated_at = ?3 WHERE id = ?1",
            params![id, mode, now()],
        )?;
        Ok(())
    }

    pub fn append_message(
        &self,
        session_id: &str,
        role: &str,
        content: &str,
        plan: Option<&Plan>,
        plan_goal: Option<&str>,
        steps: &serde_json::Value,
    ) -> Result<StoredMessage> {
        let id = format!("msg_{}", uuid::Uuid::new_v4().simple());
        let created_at = now();
        let plan_json = plan
            .map(|plan| serde_json::to_string(plan))
            .transpose()?;
        let steps_json = serde_json::to_string(steps)?;
        {
            let connection = self.lock();
            connection.execute(
                "INSERT INTO messages
                 (id, session_id, role, content, plan_json, plan_goal, steps_json, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    id,
                    session_id,
                    role,
                    content,
                    plan_json,
                    plan_goal,
                    steps_json,
                    created_at
                ],
            )?;
            connection.execute(
                "UPDATE sessions SET updated_at = ?2 WHERE id = ?1",
                params![session_id, created_at],
            )?;
            // The first user message names the conversation, truncated. It is
            // set once; a later message does not rename the session.
            if role == "user" {
                let title: String = content.chars().take(60).collect();
                connection.execute(
                    "UPDATE sessions SET title = ?2
                     WHERE id = ?1 AND (title = 'New conversation' OR title = '')",
                    params![session_id, title],
                )?;
            }
        }
        Ok(StoredMessage {
            id,
            session_id: session_id.to_string(),
            role: role.to_string(),
            content: content.to_string(),
            plan: plan.cloned(),
            plan_goal: plan_goal.map(str::to_string),
            paused: false,
            steps: steps.clone(),
            created_at,
        })
    }

    /// Record that an appended reply is a run that paused at a limit.
    ///
    /// Separate from `append_message` because only a turn that stopped knows
    /// it when the reply is written; every other writer (a user message, the
    /// HTTP append route) writes an ordinary message. An unknown id is not an
    /// error: the transcript is already written, and the tag is a label.
    pub fn mark_paused(&self, id: &str) -> Result<()> {
        self.lock().execute(
            "UPDATE messages SET paused = 1 WHERE id = ?1",
            params![id],
        )?;
        Ok(())
    }

    pub fn list_messages(&self, session_id: &str) -> Result<Vec<StoredMessage>> {
        let connection = self.lock();
        let mut statement = connection.prepare(
            "SELECT id, session_id, role, content, plan_json, plan_goal, steps_json,
                    created_at, paused
             FROM messages WHERE session_id = ?1 ORDER BY created_at ASC, rowid ASC",
        )?;
        let rows = statement.query_map(params![session_id], |row| {
            let plan_json: Option<String> = row.get(4)?;
            let steps_json: Option<String> = row.get(6)?;
            Ok(StoredMessage {
                id: row.get(0)?,
                session_id: row.get(1)?,
                role: row.get(2)?,
                content: row.get(3)?,
                plan: plan_json
                    .as_deref()
                    .and_then(|text| serde_json::from_str(text).ok()),
                plan_goal: row.get(5)?,
                paused: row.get::<_, i64>(8)? != 0,
                steps: steps_json
                    .as_deref()
                    .and_then(|text| serde_json::from_str(text).ok())
                    .unwrap_or(serde_json::Value::Array(Vec::new())),
                created_at: row.get(7)?,
            })
        })?;
        let mut messages = Vec::new();
        for row in rows {
            messages.push(row?);
        }
        Ok(messages)
    }

    /// The newest messages that fit `max_bytes`, oldest first.
    ///
    /// A turn replays the conversation and nothing else, so this reads `role`
    /// and `content` only. `list_messages` also carries each plan and its
    /// timeline rows for the reading pane; parsing those for every message in a
    /// long session was work the turn threw away, and it grew with the session
    /// no matter what the prompt budget said.
    ///
    /// The cap is bytes and the newest message is always returned. A character
    /// budget makes the final cut in `jynuu_agent::history_within_budget`, and
    /// one oversized message must not erase the conversation behind it.
    pub fn list_history(
        &self,
        session_id: &str,
        max_bytes: usize,
    ) -> Result<Vec<HistoryMessage>> {
        let connection = self.lock();
        let mut statement = connection.prepare(
            "WITH ranked AS (
                 SELECT role, content, created_at, rowid AS rid,
                        SUM(length(CAST(content AS BLOB))) OVER (
                            ORDER BY created_at DESC, rowid DESC
                        ) AS bytes_so_far
                 FROM messages WHERE session_id = ?1
             )
             SELECT role, content FROM ranked
             WHERE bytes_so_far <= ?2
                OR rid = (SELECT rid FROM ranked ORDER BY created_at DESC, rid DESC LIMIT 1)
             ORDER BY created_at ASC, rid ASC",
        )?;
        let rows = statement.query_map(params![session_id, max_bytes as i64], |row| {
            Ok(HistoryMessage { role: row.get(0)?, content: row.get(1)? })
        })?;
        let mut messages = Vec::new();
        for row in rows {
            messages.push(row?);
        }
        Ok(messages)
    }

    /// Every dialogue exchange in the session, oldest first, without plans or
    /// timeline rows. Stored thinking/reasoning rows are never returned: the
    /// checkpoint and the recent tail are built from the user/assistant
    /// transcript only.
    pub fn list_exchanges(&self, session_id: &str) -> Result<Vec<Exchange>> {
        let connection = self.lock();
        let mut statement = connection.prepare(
            "SELECT id, role, content FROM messages
             WHERE session_id = ?1 AND role IN ('user', 'assistant')
             ORDER BY created_at ASC, rowid ASC",
        )?;
        let rows = statement.query_map(params![session_id], |row| {
            Ok(Exchange { id: row.get(0)?, role: row.get(1)?, content: row.get(2)? })
        })?;
        let mut messages = Vec::new();
        for row in rows {
            messages.push(row?);
        }
        Ok(messages)
    }

    /// The recent verbatim tail after the checkpoint's coverage cursor and
    /// before `before_message_id`, bounded to `byte_limit` and returned oldest
    /// first.
    ///
    /// Reading from the coverage cursor is what keeps overlapping history and
    /// checkpoint from repeating an exchange: the checkpoint owns everything up
    /// to `covered_through`, this owns what came after it. Only `user` and
    /// `assistant` rows are replayed; stored thinking is never returned.
    pub fn recent_exchanges(
        &self,
        session_id: &str,
        before_message_id: Option<&str>,
        byte_limit: usize,
    ) -> Result<ExchangePage> {
        let connection = self.lock();
        let covered_through: Option<String> = connection
            .query_row(
                "SELECT covered_through FROM session_checkpoints WHERE session_id = ?1",
                params![session_id],
                |row| row.get(0),
            )
            .optional()?;
        let cursor_rowid: Option<i64> = match covered_through.as_deref() {
            Some(cursor) if !cursor.is_empty() => connection
                .query_row(
                    "SELECT rowid FROM messages WHERE session_id = ?1 AND id = ?2",
                    params![session_id, cursor],
                    |row| row.get(0),
                )
                .optional()?,
            _ => None,
        };
        let before_rowid: Option<i64> = match before_message_id {
            Some(id) => connection
                .query_row(
                    "SELECT rowid FROM messages WHERE session_id = ?1 AND id = ?2",
                    params![session_id, id],
                    |row| row.get(0),
                )
                .optional()?,
            None => None,
        };
        let mut statement = connection.prepare(
            "SELECT id, role, content FROM messages
             WHERE session_id = ?1
               AND role IN ('user', 'assistant')
               AND (?2 IS NULL OR rowid > ?2)
               AND (?3 IS NULL OR rowid < ?3)
             ORDER BY created_at DESC, rowid DESC",
        )?;
        let rows = statement.query_map(
            params![session_id, cursor_rowid, before_rowid],
            |row| {
                Ok(Exchange { id: row.get(0)?, role: row.get(1)?, content: row.get(2)? })
            },
        )?;
        let mut messages: Vec<Exchange> = Vec::new();
        let mut used = 0usize;
        let mut hit_budget = false;
        for row in rows {
            let exchange = row?;
            let size = exchange.content.len();
            if messages.is_empty() {
                // The newest exchange is always returned, clipped to the cap so
                // the page itself stays bounded.
                let content = if size > byte_limit {
                    truncate_bytes(&exchange.content, byte_limit)
                } else {
                    exchange.content.clone()
                };
                used += content.len();
                messages.push(Exchange { content, ..exchange });
                if size > byte_limit {
                    hit_budget = true;
                    break;
                }
                continue;
            }
            if used + size > byte_limit {
                hit_budget = true;
                break;
            }
            used += size;
            messages.push(exchange);
        }
        messages.reverse();
        let has_more = hit_budget;
        let next_before = if has_more {
            messages.first().map(|message| message.id.clone())
        } else {
            None
        };
        Ok(ExchangePage {
            messages,
            next_before,
            has_more,
            covered_through: covered_through.unwrap_or_default(),
        })
    }

    /// The checkpoint stored for a session, if any.
    pub fn load_checkpoint(&self, session_id: &str) -> Result<Option<StoredCheckpoint>> {
        let connection = self.lock();
        let stored = connection
            .query_row(
                "SELECT revision, covered_through, checkpoint_json, updated_at
                 FROM session_checkpoints WHERE session_id = ?1",
                params![session_id],
                |row| {
                    let revision: i64 = row.get(0)?;
                    Ok(StoredCheckpoint {
                        revision: revision.max(0) as u64,
                        covered_through: row.get(1)?,
                        checkpoint_json: row.get(2)?,
                        updated_at: row.get(3)?,
                    })
                },
            )
            .optional()?;
        Ok(stored)
    }

    /// Commit a checkpoint under revision comparison.
    ///
    /// A write at or below the stored revision is ignored (`Stale`), so two
    /// compactions of the same turn cannot roll coverage back. A payload that
    /// is not valid JSON is rejected before the transaction touches the row,
    /// which is what an interrupted replacement looks like from here: the
    /// original checkpoint, the transcript and the run state are untouched.
    /// The checkpoint lives in its own table, separate from `messages`.
    pub fn commit_checkpoint(
        &self,
        session_id: &str,
        revision: u64,
        covered_through: &str,
        checkpoint_json: &str,
    ) -> Result<CheckpointCommit> {
        if serde_json::from_str::<serde_json::Value>(checkpoint_json).is_err() {
            return Ok(CheckpointCommit::Rejected(
                "checkpoint payload is not valid JSON".into(),
            ));
        }
        let mut connection = self.lock();
        let transaction = connection.transaction()?;
        let current: Option<i64> = transaction
            .query_row(
                "SELECT revision FROM session_checkpoints WHERE session_id = ?1",
                params![session_id],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(current) = current {
            let current = current.max(0) as u64;
            if revision <= current {
                return Ok(CheckpointCommit::Stale { current });
            }
        }
        transaction.execute(
            "INSERT INTO session_checkpoints
             (session_id, revision, covered_through, checkpoint_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(session_id) DO UPDATE SET
                revision = excluded.revision,
                covered_through = excluded.covered_through,
                checkpoint_json = excluded.checkpoint_json,
                updated_at = excluded.updated_at",
            params![
                session_id,
                revision as i64,
                covered_through,
                checkpoint_json,
                now()
            ],
        )?;
        transaction.commit()?;
        Ok(CheckpointCommit::Committed { revision })
    }

    /// Re-commit a derived checkpoint at the same or a newer revision.
    ///
    /// Used by manual compaction and memory actions: those change the derived
    /// view at the same transcript revision, which `commit_checkpoint` rightly
    /// ignores as stale. Invalid JSON is still rejected before the row changes.
    pub fn replace_checkpoint(
        &self,
        session_id: &str,
        revision: u64,
        covered_through: &str,
        checkpoint_json: &str,
    ) -> Result<CheckpointCommit> {
        if serde_json::from_str::<serde_json::Value>(checkpoint_json).is_err() {
            return Ok(CheckpointCommit::Rejected(
                "checkpoint payload is not valid JSON".into(),
            ));
        }
        let mut connection = self.lock();
        let transaction = connection.transaction()?;
        let current: Option<i64> = transaction
            .query_row(
                "SELECT revision FROM session_checkpoints WHERE session_id = ?1",
                params![session_id],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(current) = current {
            let current = current.max(0) as u64;
            if revision < current {
                return Ok(CheckpointCommit::Stale { current });
            }
        }
        transaction.execute(
            "INSERT INTO session_checkpoints
             (session_id, revision, covered_through, checkpoint_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(session_id) DO UPDATE SET
                revision = excluded.revision,
                covered_through = excluded.covered_through,
                checkpoint_json = excluded.checkpoint_json,
                updated_at = excluded.updated_at",
            params![
                session_id,
                revision as i64,
                covered_through,
                checkpoint_json,
                now()
            ],
        )?;
        transaction.commit()?;
        Ok(CheckpointCommit::Committed { revision })
    }

    /// Every manual memory action recorded for a session, oldest entry id first.
    pub fn list_memory(&self, session_id: &str) -> Result<Vec<MemoryRecord>> {
        let connection = self.lock();
        let mut statement = connection.prepare(
            "SELECT entry_id, action, text, source_id, updated_at
             FROM session_memory WHERE session_id = ?1 ORDER BY entry_id",
        )?;
        let rows = statement.query_map(params![session_id], |row| {
            Ok(MemoryRecord {
                entry_id: row.get(0)?,
                action: row.get(1)?,
                text: row.get(2)?,
                source_id: row.get(3)?,
                updated_at: row.get(4)?,
            })
        })?;
        let mut records = Vec::new();
        for row in rows {
            records.push(row?);
        }
        Ok(records)
    }

    /// Record one manual memory action (latest action for an entry wins).
    pub fn record_memory(
        &self,
        session_id: &str,
        entry_id: &str,
        action: &str,
        text: &str,
        source_id: &str,
    ) -> Result<()> {
        self.lock().execute(
            "INSERT INTO session_memory (session_id, entry_id, action, text, source_id, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(session_id, entry_id) DO UPDATE SET
                action = excluded.action,
                text = excluded.text,
                source_id = excluded.source_id,
                updated_at = excluded.updated_at",
            params![session_id, entry_id, action, text, source_id, now()],
        )?;
        Ok(())
    }

    /// Forget a manual action (used when an entry no longer exists).
    pub fn remove_memory(&self, session_id: &str, entry_id: &str) -> Result<bool> {
        let deleted = self.lock().execute(
            "DELETE FROM session_memory WHERE session_id = ?1 AND entry_id = ?2",
            params![session_id, entry_id],
        )?;
        Ok(deleted > 0)
    }

    /// The optional note stored for a session, if any. Notes live in their own
    /// table and are never part of the checkpoint or the transcript.
    pub fn load_note(&self, session_id: &str) -> Result<Option<StoredNote>> {
        let connection = self.lock();
        let note = connection
            .query_row(
                "SELECT checkpoint_revision, note_json, updated_at
                 FROM session_notes WHERE session_id = ?1",
                params![session_id],
                |row| {
                    let revision: i64 = row.get(0)?;
                    Ok(StoredNote {
                        checkpoint_revision: revision.max(0) as u64,
                        note_json: row.get(1)?,
                        updated_at: row.get(2)?,
                    })
                },
            )
            .optional()?;
        Ok(note)
    }

    /// Store an optional note separately from the checkpoint.
    pub fn save_note(
        &self,
        session_id: &str,
        checkpoint_revision: u64,
        note_json: &str,
    ) -> Result<()> {
        self.lock().execute(
            "INSERT INTO session_notes (session_id, checkpoint_revision, note_json, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(session_id) DO UPDATE SET
                checkpoint_revision = excluded.checkpoint_revision,
                note_json = excluded.note_json,
                updated_at = excluded.updated_at",
            params![session_id, checkpoint_revision as i64, note_json, now()],
        )?;
        Ok(())
    }

    pub fn get_setting(&self, key: &str) -> Result<Option<String>> {
        let connection = self.lock();
        Ok(connection
            .query_row(
                "SELECT value FROM settings WHERE key = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()?)
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        self.lock().execute(
            "INSERT INTO settings (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }
}

fn row_to_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<SessionSummary> {
    Ok(SessionSummary {
        id: row.get(0)?,
        title: row.get(1)?,
        workspace: row.get(2)?,
        mode: row.get(3)?,
        created_at: row.get(4)?,
        updated_at: row.get(5)?,
    })
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339()
}

/// Truncate to at most `max` bytes on a character boundary.
fn truncate_bytes(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut end = max;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A session with no messages is not a conversation, and the sidebar used
    /// to show a dozen of them titled "New conversation".
    #[test]
    fn an_empty_session_is_deleted_and_a_filled_one_is_kept() {
        let store = SessionStore::in_memory().unwrap();
        let orphan = store.create_session("C:/work", "general").unwrap();
        let kept = store.create_session("C:/work", "general").unwrap();
        store
            .append_message(&kept.id, "user", "read NOTES.md", None, None, &serde_json::json!([]))
            .unwrap();

        assert_eq!(store.delete_empty_sessions().unwrap(), 1);

        let remaining: Vec<String> = store
            .list_sessions()
            .unwrap()
            .into_iter()
            .map(|session| session.id)
            .collect();
        assert_eq!(remaining, vec![kept.id], "only the filled session survives");
        assert!(
            store.get_session(&orphan.id).unwrap().is_none(),
            "the orphan is gone"
        );
    }

    /// The title is taken from the first user message, so a session only reads
    /// as a conversation once one has been stored.
    #[test]
    fn the_first_user_message_names_the_session() {
        let store = SessionStore::in_memory().unwrap();
        let session = store.create_session("C:/work", "general").unwrap();
        assert_eq!(session.title, "New conversation");

        store
            .append_message(&session.id, "user", "read NOTES.md", None, None, &serde_json::json!([]))
            .unwrap();
        assert_eq!(
            store.get_session(&session.id).unwrap().unwrap().title,
            "read NOTES.md"
        );

        // A later message does not rename it.
        store
            .append_message(&session.id, "user", "and the pricing file", None, None, &serde_json::json!([]))
            .unwrap();
        assert_eq!(
            store.get_session(&session.id).unwrap().unwrap().title,
            "read NOTES.md"
        );
    }

    #[test]
    fn a_conversation_round_trips_with_its_plan() {
        let store = SessionStore::in_memory().unwrap();
        let session = store.create_session("C:/work", "general").unwrap();
        store
            .append_message(&session.id, "user", "read NOTES.md", None, None, &serde_json::json!([]))
            .unwrap();
        let plan = Plan {
            goal: "read it".into(),
            steps: vec![jynuu_protocol::PlanStep {
                number: 1,
                description: "Read NOTES.md".into(),
                tool: Some("read".into()),
                ..Default::default()
            }],
            deliverables: Vec::new(),
            remaining: Vec::new(),
            scope: Vec::new(),
        };
        store
            .append_message(
                &session.id,
                "assistant",
                "It says hello.",
                Some(&plan),
                Some("read it"),
                &serde_json::json!([{"kind": "tool_call", "content": "Read NOTES.md"}]),
            )
            .unwrap();
        let messages = store.list_messages(&session.id).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].plan.as_ref().unwrap().goal, "read it");
        assert_eq!(messages[1].steps[0]["kind"], "tool_call");
        assert_eq!(
            store.get_session(&session.id).unwrap().unwrap().title,
            "read NOTES.md"
        );
    }

    #[test]
    fn history_is_the_newest_messages_oldest_first() {
        let store = SessionStore::in_memory().unwrap();
        let session = store.create_session("C:/work", "general").unwrap();
        // Three messages written inside the same second: the order still has to
        // be the order they were appended in.
        for text in ["one", "two", "three"] {
            store
                .append_message(&session.id, "user", text, None, None, &serde_json::json!([]))
                .unwrap();
        }
        let history = store.list_history(&session.id, 1_000).unwrap();
        assert_eq!(history.len(), 3);
        assert_eq!(history[0].content, "one");
        assert_eq!(history[2].content, "three");
    }

    #[test]
    fn history_stops_at_its_cap_and_keeps_the_newest() {
        let store = SessionStore::in_memory().unwrap();
        let session = store.create_session("C:/work", "general").unwrap();
        for text in ["a".repeat(50), "b".repeat(50), "c".repeat(10)] {
            store
                .append_message(&session.id, "user", &text, None, None, &serde_json::json!([]))
                .unwrap();
        }
        let history = store.list_history(&session.id, 30).unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].content, "c".repeat(10));

        // One message larger than the whole cap is still the conversation's
        // latest word, so it is returned rather than dropped.
        let history = store.list_history(&session.id, 5).unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].content, "c".repeat(10));
    }

    #[test]
    fn deleting_a_session_deletes_its_messages() {
        let store = SessionStore::in_memory().unwrap();
        let session = store.create_session("C:/work", "general").unwrap();
        store
            .append_message(&session.id, "user", "hi", None, None, &serde_json::json!([]))
            .unwrap();
        assert!(store.delete_session(&session.id).unwrap());
        assert!(store.list_messages(&session.id).unwrap().is_empty());
    }

    /// An older database keeps its transcript; the checkpoint table is added
    /// additively with an empty cursor and no checkpoint row.
    #[test]
    fn a_version_one_database_migrates_additively_with_empty_checkpoint_defaults() {
        let path = std::env::temp_dir().join(format!(
            "jynuu-store-migrate-{}.db",
            uuid::Uuid::new_v4().simple()
        ));
        {
            let connection = Connection::open(&path).unwrap();
            connection
                .execute_batch(
                    r#"
                    CREATE TABLE sessions (
                        id TEXT PRIMARY KEY, title TEXT NOT NULL,
                        workspace TEXT NOT NULL DEFAULT '', mode TEXT NOT NULL DEFAULT 'general',
                        created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                    );
                    CREATE TABLE messages (
                        id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL,
                        content TEXT NOT NULL, plan_json TEXT, plan_goal TEXT,
                        steps_json TEXT, created_at TEXT NOT NULL
                    );
                    CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    INSERT INTO sessions VALUES ('ses_old', 'old', 'C:/work', 'general', '2026-01-01', '2026-01-01');
                    INSERT INTO messages VALUES ('msg_old', 'ses_old', 'user', 'keep this', NULL, NULL, '[]', '2026-01-01');
                    PRAGMA user_version = 1;
                    "#,
                )
                .unwrap();
        }
        let store = SessionStore::open(&path).unwrap();
        assert!(store.load_checkpoint("ses_old").unwrap().is_none());
        let kept = store.list_messages("ses_old").unwrap();
        assert_eq!(kept.len(), 1);
        assert!(!kept[0].paused, "an old row migrates as an ordinary reply");
        let page = store.recent_exchanges("ses_old", None, 1_000).unwrap();
        assert_eq!(page.messages.len(), 1);
        assert_eq!(page.messages[0].content, "keep this");
        assert!(page.covered_through.is_empty());
        let _ = std::fs::remove_file(&path);
    }

    /// A reply that paused at a limit keeps that status across a reload, and
    /// an ordinary reply stays ordinary.
    #[test]
    fn a_paused_reply_is_remembered_after_a_reload() {
        let store = SessionStore::in_memory().unwrap();
        let session = store.create_session("C:/work", "general").unwrap();
        let paused = store
            .append_message(
                &session.id,
                "assistant",
                "Stopped after 4 of 4 model calls",
                None,
                None,
                &serde_json::json!([]),
            )
            .unwrap();
        assert!(!paused.paused, "a fresh reply is not paused until the turn says so");
        store.mark_paused(&paused.id).unwrap();
        let done = store
            .append_message(&session.id, "assistant", "done", None, None, &serde_json::json!([]))
            .unwrap();
        let messages = store.list_messages(&session.id).unwrap();
        let flags: Vec<bool> = messages.iter().map(|message| message.paused).collect();
        assert_eq!(flags, vec![true, false], "only the paused reply carries the tag");
        assert_eq!(messages[0].id, paused.id);
        assert_eq!(messages[1].id, done.id);
    }

    /// Commits compare revisions; stale and corrupt replacements leave the
    /// original checkpoint untouched.
    #[test]
    fn checkpoint_commit_ignores_stale_writes_and_rejects_a_bad_payload() {
        let store = SessionStore::in_memory().unwrap();
        let session = store.create_session("C:/work", "general").unwrap();
        let first = store
            .commit_checkpoint(&session.id, 2, "msg_2", r#"{"revision":2}"#)
            .unwrap();
        assert_eq!(first, CheckpointCommit::Committed { revision: 2 });

        let same = store
            .commit_checkpoint(&session.id, 2, "msg_2", r#"{"revision":2}"#)
            .unwrap();
        assert_eq!(same, CheckpointCommit::Stale { current: 2 });
        let older = store
            .commit_checkpoint(&session.id, 1, "msg_1", r#"{"revision":1}"#)
            .unwrap();
        assert_eq!(older, CheckpointCommit::Stale { current: 2 });

        // An interrupted replacement: half a JSON document is rejected before
        // the stored row is touched.
        let broken = store
            .commit_checkpoint(&session.id, 3, "msg_3", r#"{"revision":3"#)
            .unwrap();
        assert!(matches!(broken, CheckpointCommit::Rejected(_)));
        let stored = store.load_checkpoint(&session.id).unwrap().unwrap();
        assert_eq!(stored.revision, 2);
        assert_eq!(stored.covered_through, "msg_2");
        assert_eq!(stored.checkpoint_json, r#"{"revision":2}"#);

        let newer = store
            .commit_checkpoint(&session.id, 3, "msg_3", r#"{"revision":3}"#)
            .unwrap();
        assert_eq!(newer, CheckpointCommit::Committed { revision: 3 });
        let stored = store.load_checkpoint(&session.id).unwrap().unwrap();
        assert_eq!(stored.revision, 3);
        assert_eq!(stored.covered_through, "msg_3");
    }

    /// The recent tail starts after the checkpoint's coverage cursor, pages
    /// backwards before `before_message_id`, stays inside its byte cap, and
    /// never replays stored thinking.
    #[test]
    fn recent_exchanges_pages_after_coverage_without_repeating_or_replaying_thinking() {
        let store = SessionStore::in_memory().unwrap();
        let session = store.create_session("C:/work", "general").unwrap();
        let mut ids = Vec::new();
        for text in ["one", "two", "three", "four", "five"] {
            let role = if ids.len() % 2 == 0 { "user" } else { "assistant" };
            ids.push(
                store
                    .append_message(&session.id, role, text, None, None, &serde_json::json!([]))
                    .unwrap()
                    .id,
            );
        }
        // A stored thinking/reasoning row is never part of the transcript tail.
        store
            .append_message(&session.id, "thinking", "hidden reasoning", None, None, &serde_json::json!([]))
            .unwrap();

        // Cover through the second message.
        store
            .commit_checkpoint(&session.id, 1, &ids[1], r#"{"revision":1}"#)
            .unwrap();
        let page = store.recent_exchanges(&session.id, None, 1_000).unwrap();
        let contents: Vec<&str> = page.messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents, vec!["three", "four", "five"], "{contents:?}");
        assert!(!page.has_more);
        assert_eq!(page.covered_through, ids[1]);

        // Page backwards before the fourth message: only the third remains.
        let older = store
            .recent_exchanges(&session.id, Some(&ids[3]), 1_000)
            .unwrap();
        let contents: Vec<&str> = older.messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents, vec!["three"], "{contents:?}");

        // A small byte cap keeps the newest exchange and flags that older ones
        // remain; an oversized newest exchange is clipped to the cap.
        let bounded = store.recent_exchanges(&session.id, None, 5).unwrap();
        assert_eq!(bounded.messages.len(), 1);
        assert_eq!(bounded.messages[0].content, "five");
        assert!(bounded.has_more);
        assert_eq!(bounded.next_before.as_deref(), Some(ids[4].as_str()));
        let clipped = store.recent_exchanges(&session.id, None, 2).unwrap();
        assert_eq!(clipped.messages.len(), 1);
        assert!(clipped.messages[0].content.len() <= 2, "{:?}", clipped.messages[0]);
        assert!(clipped.has_more);
    }

    /// Manual memory actions and optional notes live in their own tables: they
    /// never touch the transcript, a same-revision replacement updates the
    /// derived view, and an older database migrates additively.
    #[test]
    fn context_controls_memory_and_notes_are_separate_from_transcript() {
        let store = SessionStore::in_memory().unwrap();
        let session = store.create_session("C:/work", "general").unwrap();
        let message = store
            .append_message(
                &session.id,
                "user",
                "No new dependencies. Keep the notes file tidy.",
                None,
                None,
                &serde_json::json!([]),
            )
            .unwrap();

        store
            .record_memory(&session.id, "msg_1#e0", "pin", "No new dependencies", &message.id)
            .unwrap();
        store
            .record_memory(&session.id, "msg_1#e0", "unpin", "", "")
            .unwrap();
        let records = store.list_memory(&session.id).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].action, "unpin");

        // A same-revision replace updates the derived checkpoint, while the
        // ordinary revision-checked commit still treats it as stale.
        let first = store
            .commit_checkpoint(&session.id, 1, &message.id, r#"{"revision":1}"#)
            .unwrap();
        assert_eq!(first, CheckpointCommit::Committed { revision: 1 });
        let stale = store
            .commit_checkpoint(&session.id, 1, &message.id, r#"{"revision":1,"pin":true}"#)
            .unwrap();
        assert_eq!(stale, CheckpointCommit::Stale { current: 1 });
        let replaced = store
            .replace_checkpoint(&session.id, 1, &message.id, r#"{"revision":1,"pin":true}"#)
            .unwrap();
        assert_eq!(replaced, CheckpointCommit::Committed { revision: 1 });
        assert!(store
            .load_checkpoint(&session.id)
            .unwrap()
            .unwrap()
            .checkpoint_json
            .contains("pin"));

        // A note is stored apart from the checkpoint and the transcript.
        store.save_note(&session.id, 1, r#"{"text":"note"}"#).unwrap();
        assert_eq!(store.load_note(&session.id).unwrap().unwrap().checkpoint_revision, 1);
        assert_eq!(store.list_messages(&session.id).unwrap().len(), 1);
        assert_eq!(
            store.load_checkpoint(&session.id).unwrap().unwrap().checkpoint_json,
            r#"{"revision":1,"pin":true}"#
        );

        // Deleting the session cascades to memory and notes.
        assert!(store.delete_session(&session.id).unwrap());
        assert!(store.list_memory(&session.id).unwrap().is_empty());
        assert!(store.load_note(&session.id).unwrap().is_none());
    }
}
