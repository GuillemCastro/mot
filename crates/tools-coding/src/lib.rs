//! `mot-tools-coding`: native coding tools (`read`, `edit`, `write`, `bash`,
//! `grep`, `glob`) implementing `mot_core::Tool`.
//!
//! Everything runs in-process on Rust libraries (`memchr`, `xxhash-rust`,
//! `ignore`, `grep-*`); the only subprocess is the one `bash` is asked to run.
//!
//! `read` and `grep` print lines as `<line>:<hash> | <content>` where `hash` is
//! the same 4-hex-digit content hash everywhere, so `line:hash` anchors from
//! either tool can be passed to `edit`.

mod edit;
mod fsutil;
mod glob;
mod grep;
mod lines;
mod mutation_queue;
mod paths;
mod read;
mod walk;
mod write;

#[cfg(unix)]
mod bash;

#[cfg(test)]
mod tests;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use mot_core::{ToolError, ToolRegistry};
use serde::de::DeserializeOwned;
use serde_json::Value;

#[cfg(unix)]
pub use bash::BashTool;
pub use edit::EditTool;
pub use glob::GlobTool;
pub use grep::GrepTool;
pub use read::ReadTool;
pub use write::WriteTool;

/// Largest result `read`, `grep` and `glob` return, in bytes (about 8k
/// tokens). Past it the output is cut with a note telling the model how to
/// continue; every byte of a result is re-sent on each later turn.
pub(crate) const MAX_RESULT_BYTES: usize = 32 * 1024;

#[derive(Debug, Clone)]
pub struct CodingConfig {
    /// Let file tools reach outside the working directory (absolute paths,
    /// `..`, symlinks). Off by default. `bash` is not confined either way.
    pub allow_outside_cwd: bool,
    /// Extra directories `read` (only) may reach outside the working
    /// directory, e.g. skill directories.
    pub read_roots: Vec<PathBuf>,
    /// Default `bash` timeout.
    pub bash_timeout: Duration,
    /// Bytes of `bash` output kept (the last part; the rest is dropped).
    pub bash_max_output: usize,
    /// Where `bash` saves the full output once it outgrows `bash_max_output`,
    /// so the model can read what the result dropped. `None` drops it for
    /// good. The directory must be readable by `read` (see `read_roots`).
    pub bash_spill_dir: Option<PathBuf>,
}

impl Default for CodingConfig {
    fn default() -> Self {
        Self {
            allow_outside_cwd: false,
            read_roots: Vec::new(),
            bash_timeout: Duration::from_secs(30),
            bash_max_output: 16_000,
            bash_spill_dir: None,
        }
    }
}

/// Register the full toolset with default settings.
pub fn register_coding_tools(registry: &mut ToolRegistry) {
    register_coding_tools_with(registry, CodingConfig::default());
}

pub fn register_coding_tools_with(registry: &mut ToolRegistry, config: CodingConfig) {
    let config = Arc::new(config);
    registry.register(Arc::new(ReadTool::new(config.clone())));
    registry.register(Arc::new(EditTool::new(config.clone())));
    registry.register(Arc::new(WriteTool::new(config.clone())));
    registry.register(Arc::new(GrepTool::new(config.clone())));
    registry.register(Arc::new(GlobTool::new(config.clone())));
    #[cfg(unix)]
    registry.register(Arc::new(BashTool::new(config)));
}

pub(crate) fn parse_input<T: DeserializeOwned>(input: Value) -> Result<T, ToolError> {
    serde_json::from_value(input).map_err(|e| ToolError::InvalidInput(e.to_string()))
}

#[cfg(test)]
pub(crate) mod testutil {
    use std::path::Path;
    use std::sync::Arc;

    use mot_core::{AgentEvent, CancellationToken, ToolContext, ToolRegistry};
    use tokio::sync::{RwLock, mpsc};

    /// Context rooted at `cwd`. Keep the receiver alive for approval events.
    pub fn ctx(cwd: &Path) -> (ToolContext, mpsc::UnboundedReceiver<AgentEvent>) {
        let (events, rx) = mpsc::unbounded_channel();
        let ctx = ToolContext {
            call_id: "test".into(),
            cwd: cwd.to_path_buf(),
            cancel: CancellationToken::new(),
            events,
            registry: Arc::new(RwLock::new(ToolRegistry::new())),
        };
        (ctx, rx)
    }

    /// Write `files` (path, content) under a fresh temp dir.
    pub fn tree(files: &[(&str, &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (path, content) in files {
            let p = dir.path().join(path);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, content).unwrap();
        }
        dir
    }
}
