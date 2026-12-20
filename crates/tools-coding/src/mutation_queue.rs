//! Shared FIFO reservations for built-in file mutations.

use std::collections::HashMap;
use std::future::{poll_fn, ready};
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::task::Poll;

use mot_core::{ToolContext, ToolError, ToolReadiness};
use serde_json::Value;
use tokio::sync::Mutex as AsyncMutex;

use crate::paths::Workspace;

static TARGETS: LazyLock<Mutex<HashMap<PathBuf, Weak<AsyncMutex<()>>>>> =
    LazyLock::new(Mutex::default);

pub(crate) async fn prepare(
    input: &Value,
    ctx: &ToolContext,
    allow_outside: bool,
) -> Result<Option<ToolReadiness>, ToolError> {
    let Some(path) = input.get("path").and_then(Value::as_str) else {
        // The tool's argument parser will reject the missing or invalid path.
        return Ok(None);
    };
    let path = Workspace::new(&ctx.cwd, allow_outside)
        .await?
        .resolve(path)
        .await?;
    let lock = {
        let mut targets = TARGETS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        targets.retain(|_, lock| lock.strong_count() > 0);
        let entry = targets.entry(path).or_default();
        if let Some(lock) = entry.upgrade() {
            lock
        } else {
            let lock = Arc::new(AsyncMutex::new(()));
            *entry = Arc::downgrade(&lock);
            lock
        }
    };
    let mut acquire = Box::pin(lock.lock_owned());
    // Tokio queues on first poll. Reserve now, in model order, rather than
    // when the executor happens to poll the returned readiness future.
    let first_poll = poll_fn(|cx| Poll::Ready(acquire.as_mut().poll(cx))).await;
    let readiness: ToolReadiness = match first_poll {
        Poll::Ready(guard) => Box::pin(ready(Box::new(guard) as Box<dyn Send>)),
        Poll::Pending => Box::pin(async move { Box::new(acquire.await) as Box<dyn Send> }),
    };
    Ok(Some(readiness))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::{CodingConfig, EditTool, WriteTool, testutil};
    use mot_core::Tool;
    use serde_json::json;

    #[tokio::test]
    async fn aliased_edits_and_writes_reserve_in_order_even_if_polled_in_reverse() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("real")).unwrap();
        std::os::unix::fs::symlink("real", dir.path().join("alias")).unwrap();
        let (ctx, _) = testutil::ctx(dir.path());
        let config = Arc::new(CodingConfig::default());
        let edit = EditTool::new(config.clone());
        let write = WriteTool::new(config);
        let actual = json!({"path": "./real/new.txt"});
        let alias = json!({"path": "alias/new.txt"});

        let first = write.prepare(&actual, &ctx).await.unwrap().unwrap();
        let cancelled = edit.prepare(&alias, &ctx).await.unwrap().unwrap();
        let mut second = edit.prepare(&alias, &ctx).await.unwrap().unwrap();
        let mut third = write.prepare(&actual, &ctx).await.unwrap().unwrap();
        let other = edit
            .prepare(&json!({"path": "other.txt"}), &ctx)
            .await
            .unwrap()
            .unwrap();
        assert!(poll_once(other).await.is_ready());
        assert!(poll_once(third.as_mut()).await.is_pending());
        assert!(poll_once(second.as_mut()).await.is_pending());

        drop(cancelled);
        drop(first);
        assert!(poll_once(third.as_mut()).await.is_pending());
        let Poll::Ready(guard) = poll_once(second).await else {
            panic!("second reservation not ready")
        };
        assert!(poll_once(third.as_mut()).await.is_pending());
        drop(guard);
        assert!(poll_once(third).await.is_ready());
    }

    async fn poll_once<F: Future + Unpin>(mut future: F) -> Poll<F::Output> {
        poll_fn(|cx| Poll::Ready(std::pin::Pin::new(&mut future).poll(cx))).await
    }
}
