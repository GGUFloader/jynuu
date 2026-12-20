use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum LoaderError {
    #[error("configuration error: {0}")]
    Config(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("model error: {0}")]
    Model(String),
    /// The engine rejected the call because the input is larger than its
    /// context window (or local admission refused it before sending). Kept
    /// apart from every other model failure so one smaller rebuild can be
    /// tried, once, and nothing else is mistaken for a prompt overflow.
    #[error("{0}")]
    InputContextExceeded(String),
    /// The engine stopped at its generation ceiling before finishing. A
    /// fragment is not an answer and not a prompt overflow.
    #[error("{0}")]
    OutputTruncated(String),
    /// The engine could not allocate memory for the call. Not prompt overflow.
    #[error("{0}")]
    OutOfMemory(String),
    /// The request never produced a usable response: connection failure,
    /// stall or timeout. Not prompt overflow.
    #[error("{0}")]
    Transport(String),
    #[error("tool error: {0}")]
    Tool(String),
    #[error("database error: {0}")]
    Database(String),
    #[error("path escapes the workspace: {0}")]
    PathEscape(PathBuf),
    #[error("approval denied")]
    ApprovalDenied,
    #[error("cancelled")]
    Cancelled,
    #[error("not implemented yet: {0}")]
    NotImplemented(String),
    #[error("{0}")]
    Other(String),
}

/// The SQLite conversion lives behind a feature, so this crate does not depend
/// on a database unless a crate that stores something turns it on. The store
/// crate enables it; nothing else does.
#[cfg(feature = "sqlite")]
impl From<rusqlite::Error> for LoaderError {
    fn from(error: rusqlite::Error) -> Self {
        LoaderError::Database(error.to_string())
    }
}

pub type Result<T> = std::result::Result<T, LoaderError>;
