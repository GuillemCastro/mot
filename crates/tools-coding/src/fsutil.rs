//! Small filesystem helpers shared by the tools.

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use mot_core::ToolError;

/// Bytes inspected for NUL when deciding whether a file is binary.
pub const BINARY_PROBE_BYTES: usize = 8192;

pub fn looks_binary(head: &[u8]) -> bool {
    memchr::memchr(0, head).is_some()
}

pub fn io_error(what: &str, path: &Path, e: io::Error) -> ToolError {
    let reason = match e.kind() {
        io::ErrorKind::NotFound => "no such file or directory".to_string(),
        io::ErrorKind::PermissionDenied => "permission denied".to_string(),
        _ => e.to_string(),
    };
    ToolError::Failed(format!("cannot {what} {}: {reason}", path.display()))
}

/// Write `data` to `path` via a sibling temp file and rename, so readers see
/// either the old or the new content. `like` supplies permissions to keep.
pub async fn atomic_write(
    path: &Path,
    data: &[u8],
    like: Option<std::fs::Permissions>,
) -> io::Result<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "path has no file name"))?;
    let tmp = path.with_file_name(format!(
        ".{}.mot-tmp-{}-{}",
        name.to_string_lossy(),
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let result = async {
        tokio::fs::write(&tmp, data).await?;
        if let Some(perms) = like {
            tokio::fs::set_permissions(&tmp, perms).await?;
        }
        tokio::fs::rename(&tmp, path).await
    }
    .await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&tmp).await;
    }
    result
}
