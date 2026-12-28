//! Where `mot` keeps its files: XDG directories on Linux and macOS, the
//! roaming application data folder on Windows.

use std::path::PathBuf;

use etcetera::BaseStrategy;

const APP: &str = "mot";

/// Holds `config.toml` and `mcp.toml`.
pub fn config_dir() -> Option<PathBuf> {
    Some(
        etcetera::choose_base_strategy()
            .ok()?
            .config_dir()
            .join(APP),
    )
}

/// Holds sessions, spilled tool output and runtime state.
pub fn data_dir() -> Option<PathBuf> {
    Some(etcetera::choose_base_strategy().ok()?.data_dir().join(APP))
}

/// The user's home directory.
pub fn home_dir() -> Option<PathBuf> {
    etcetera::home_dir().ok()
}
