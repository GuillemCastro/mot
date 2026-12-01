//! Shared `.gitignore`-aware directory walker setup for `grep` and `glob`.

use std::path::Path;

use ignore::WalkBuilder;
use ignore::gitignore::{Gitignore, GitignoreBuilder};
use mot_core::ToolError;

/// Walker over `root` that honors `.gitignore`/`.ignore` even outside a git
/// repository and includes hidden files (but never `.git`).
pub fn builder(root: &Path) -> WalkBuilder {
    let mut b = WalkBuilder::new(root);
    b.hidden(false)
        .require_git(false)
        .filter_entry(|e| e.file_name() != ".git");
    b
}

/// User-supplied glob, matched with gitignore pattern syntax (`*.rs`,
/// `src/**/*.toml`, `/Cargo.toml`) relative to the search root.
///
/// This is a plain filter applied to the walker's output, deliberately not an
/// `ignore` override: overrides would re-include files that `.gitignore`
/// excludes, and ignored files must never be returned.
#[derive(Clone)]
pub struct GlobFilter(Option<Gitignore>);

impl GlobFilter {
    pub fn new(root: &Path, glob: Option<&str>) -> Result<Self, ToolError> {
        let Some(glob) = glob.filter(|g| !g.trim().is_empty()) else {
            return Ok(Self(None));
        };
        // A single-file search root has nothing to match relative paths against.
        if !root.is_dir() {
            return Ok(Self(None));
        }
        let invalid =
            |e: ignore::Error| ToolError::InvalidInput(format!("invalid glob {glob:?}: {e}"));
        let mut b = GitignoreBuilder::new(root);
        b.add_line(None, glob).map_err(invalid)?;
        Ok(Self(Some(b.build().map_err(invalid)?)))
    }

    /// `path` must lie under the root given to `new` (walker output does).
    pub fn allows(&self, path: &Path) -> bool {
        match &self.0 {
            None => true,
            Some(g) => g.matched_path_or_any_parents(path, false).is_ignore(),
        }
    }
}
