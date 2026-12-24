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
/// `src/**/*.toml`, `/Cargo.toml`) relative to the search root. A leading `!`
/// keeps every file except the matching ones, like ripgrep's `--glob`.
///
/// This is a plain filter applied to the walker's output, deliberately not an
/// `ignore` override: overrides would re-include files that `.gitignore`
/// excludes, and ignored files must never be returned.
#[derive(Clone)]
pub struct GlobFilter {
    matcher: Option<Gitignore>,
    exclude: bool,
}

impl GlobFilter {
    const ALL: Self = Self {
        matcher: None,
        exclude: false,
    };

    pub fn new(root: &Path, glob: Option<&str>) -> Result<Self, ToolError> {
        let Some(glob) = glob.filter(|g| !g.trim().is_empty()) else {
            return Ok(Self::ALL);
        };
        // A single-file search root has nothing to match relative paths against.
        if !root.is_dir() {
            return Ok(Self::ALL);
        }
        let invalid =
            |e: ignore::Error| ToolError::InvalidInput(format!("invalid glob {glob:?}: {e}"));
        let mut b = GitignoreBuilder::new(root);
        b.add_line(None, glob).map_err(invalid)?;
        Ok(Self {
            matcher: Some(b.build().map_err(invalid)?),
            exclude: glob.starts_with('!'),
        })
    }

    /// `path` must lie under the root given to `new` (walker output does).
    pub fn allows(&self, path: &Path) -> bool {
        let Some(matcher) = &self.matcher else {
            return true;
        };
        let matched = matcher.matched_path_or_any_parents(path, false);
        if self.exclude {
            // In gitignore syntax a `!` pattern marks its matches as whitelisted.
            !matched.is_whitelist()
        } else {
            matched.is_ignore()
        }
    }
}
