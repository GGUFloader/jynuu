//! Port of OpenCode `packages/core/src/tool/search.ts` and the search limits in
//! `packages/core/src/filesystem.ts`.

use std::future::Future;
use std::time::Duration;

pub const DEFAULT_SEARCH_LIMIT: usize = 100;
pub const DEFAULT_SEARCH_TIMEOUT_MS: u64 = 30_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bounded<T> {
    pub items: Vec<T>,
    pub truncated: bool,
}

#[derive(Debug)]
pub enum SearchError<E> {
    TimedOut,
    Search(E),
}

impl<E> SearchError<E> {
    pub fn timeout_message() -> String {
        format!(
            "Search timed out after {} seconds. Consider using a more specific path or pattern.",
            DEFAULT_SEARCH_TIMEOUT_MS / 1000
        )
    }

    pub fn map<F: FnOnce(E) -> String>(self, describe: F) -> String {
        match self {
            Self::TimedOut => Self::timeout_message(),
            Self::Search(error) => describe(error),
        }
    }
}

/// `ToolSearch.bounded`: ask for one result past the limit so truncation is
/// known without a second search, and fail after the search timeout.
pub async fn bounded<T, E, F, Fut>(limit: usize, search: F) -> Result<Bounded<T>, SearchError<E>>
where
    F: FnOnce(usize) -> Fut,
    Fut: Future<Output = Result<Vec<T>, E>>,
{
    let timeout = Duration::from_millis(DEFAULT_SEARCH_TIMEOUT_MS);
    let result = tokio::time::timeout(timeout, search(limit + 1)).await;
    match result {
        Err(_) => Err(SearchError::TimedOut),
        Ok(Err(error)) => Err(SearchError::Search(error)),
        Ok(Ok(mut items)) => {
            let truncated = items.len() > limit;
            items.truncate(limit);
            Ok(Bounded { items, truncated })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn bounded_asks_for_one_extra_and_reports_truncation() {
        let seen = std::cell::Cell::new(0usize);
        let result = bounded(2, |limit| {
            seen.set(limit);
            async move { Ok::<Vec<u8>, ()>((0..limit as u8).collect()) }
        })
        .await
        .unwrap();
        assert_eq!(seen.get(), 3);
        assert_eq!(result.items, vec![0, 1]);
        assert!(result.truncated);
    }

    #[tokio::test]
    async fn bounded_without_truncation_keeps_everything() {
        let result = bounded(5, |_| async { Ok::<Vec<u8>, ()>(vec![1, 2]) }).await.unwrap();
        assert_eq!(result.items, vec![1, 2]);
        assert!(!result.truncated);
    }

    #[test]
    fn timeout_message_matches_the_ts_text() {
        assert_eq!(
            SearchError::<()>::timeout_message(),
            "Search timed out after 30 seconds. Consider using a more specific path or pattern."
        );
    }
}
