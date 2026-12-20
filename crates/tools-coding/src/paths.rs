//! Workspace confinement: resolve tool paths against `ctx.cwd`.

use std::ffi::OsString;
use std::io;
use std::path::{Component, Path, PathBuf};

use mot_core::ToolError;

/// The directory tools operate in, canonicalized once per call.
pub struct Workspace {
    root: PathBuf,
    allow_outside: bool,
}

impl Workspace {
    pub(crate) async fn mutation_key(
        input: &serde_json::Value,
        cwd: &Path,
        allow_outside: bool,
    ) -> Result<Option<PathBuf>, ToolError> {
        let Some(path) = input.get("path").and_then(serde_json::Value::as_str) else {
            // The tool's argument parser will reject the missing or invalid path.
            return Ok(None);
        };
        Self::new(cwd, allow_outside)
            .await?
            .resolve(path)
            .await
            .map(Some)
    }
    pub async fn new(cwd: &Path, allow_outside: bool) -> Result<Self, ToolError> {
        let root = tokio::fs::canonicalize(cwd).await.map_err(|e| {
            ToolError::Failed(format!(
                "cannot resolve working directory {}: {e}",
                cwd.display()
            ))
        })?;
        Ok(Self {
            root,
            allow_outside,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolve `raw` (relative to the workspace, or absolute). Symlinks are
    /// followed and the result must stay inside the workspace unless
    /// `allow_outside` is set. Missing trailing components are allowed so new
    /// files can be created.
    pub async fn resolve(&self, raw: &str) -> Result<PathBuf, ToolError> {
        let resolved = self.resolve_unconfined(raw).await?;
        self.confine(raw, resolved)
    }

    /// Like [`Workspace::resolve`], but a path inside any of `read_roots` is
    /// accepted too. For read-only access (e.g. skill directories).
    pub async fn resolve_for_read(
        &self,
        raw: &str,
        read_roots: &[PathBuf],
    ) -> Result<PathBuf, ToolError> {
        let resolved = self.resolve_unconfined(raw).await?;
        if self.allow_outside || resolved.starts_with(&self.root) {
            return Ok(resolved);
        }
        for root in read_roots {
            // Canonicalize so symlinked roots match the resolved path.
            if let Ok(root) = tokio::fs::canonicalize(root).await
                && resolved.starts_with(&root)
            {
                return Ok(resolved);
            }
        }
        self.confine(raw, resolved)
    }

    async fn resolve_unconfined(&self, raw: &str) -> Result<PathBuf, ToolError> {
        if raw.trim().is_empty() {
            return Err(ToolError::InvalidInput("path must not be empty".into()));
        }
        let joined = lexical_normalize(&self.root.join(raw));
        canonicalize_lenient(&joined)
            .await
            .map_err(|e| ToolError::Failed(format!("cannot resolve {raw}: {e}")))
    }

    fn confine(&self, raw: &str, resolved: PathBuf) -> Result<PathBuf, ToolError> {
        if !self.allow_outside && !resolved.starts_with(&self.root) {
            return Err(ToolError::Failed(format!(
                "path {raw} is outside the working directory {}",
                self.root.display()
            )));
        }
        Ok(resolved)
    }

    /// Workspace-relative form for output; absolute when outside.
    pub fn display(&self, path: &Path) -> String {
        path.strip_prefix(&self.root)
            .unwrap_or(path)
            .to_string_lossy()
            .into_owned()
    }
}

/// Remove `.` and fold `..` without touching the filesystem.
fn lexical_normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Canonicalize the longest existing prefix and re-append the missing rest.
async fn canonicalize_lenient(p: &Path) -> io::Result<PathBuf> {
    let mut missing: Vec<OsString> = Vec::new();
    let mut cur = p.to_path_buf();
    loop {
        match tokio::fs::canonicalize(&cur).await {
            Ok(mut resolved) => {
                resolved.extend(missing.iter().rev());
                return Ok(resolved);
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let Some(name) = cur.file_name().map(|n| n.to_owned()) else {
                    return Err(e);
                };
                missing.push(name);
                cur.pop();
            }
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn ws(dir: &Path, allow: bool) -> Workspace {
        Workspace::new(dir, allow).await.unwrap()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn edit_and_write_share_a_key_for_aliases_of_a_new_file() {
        use mot_core::Tool;
        use serde_json::json;
        use std::sync::Arc;

        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("real")).unwrap();
        std::os::unix::fs::symlink("real", dir.path().join("alias")).unwrap();
        let config = Arc::new(crate::CodingConfig::default());
        let edit = crate::edit::EditTool::new(config.clone());
        let write = crate::write::WriteTool::new(config);
        let write_key = write
            .mutation_key(&json!({"path": "./real/new.txt"}), dir.path())
            .await
            .unwrap();
        assert_eq!(
            write_key,
            Some(ws(dir.path(), false).await.root().join("real/new.txt"))
        );
        assert_eq!(
            edit.mutation_key(&json!({"path": "alias/new.txt"}), dir.path())
                .await
                .unwrap(),
            write_key,
        );
    }

    #[tokio::test]
    async fn resolves_relative_and_new_paths_inside_the_workspace() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("src")).unwrap();
        let w = ws(dir.path(), false).await;

        let existing = w.resolve("src/../src").await.unwrap();
        assert_eq!(existing, w.root().join("src"));
        let new = w.resolve("src/deep/new.rs").await.unwrap();
        assert_eq!(new, w.root().join("src/deep/new.rs"));
        assert_eq!(w.display(&new), "src/deep/new.rs");
    }

    #[tokio::test]
    async fn rejects_traversal_and_absolute_paths_outside() {
        let dir = tempfile::tempdir().unwrap();
        let w = ws(dir.path(), false).await;
        for bad in ["../x", "a/../../x", "/etc/passwd"] {
            let err = w.resolve(bad).await.unwrap_err().to_string();
            assert!(
                err.contains("outside the working directory"),
                "{bad}: {err}"
            );
        }
        assert!(w.resolve("").await.is_err());
    }

    #[tokio::test]
    async fn outside_paths_are_allowed_only_when_explicitly_enabled() {
        let dir = tempfile::tempdir().unwrap();
        let w = ws(dir.path(), true).await;
        assert!(w.resolve("/etc/hostname").await.is_ok());
        assert!(w.resolve("../sibling").await.is_ok());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn symlinks_cannot_be_used_to_escape() {
        let inside = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret"), "s").unwrap();
        std::os::unix::fs::symlink(outside.path(), inside.path().join("link")).unwrap();
        let w = ws(inside.path(), false).await;

        assert!(w.resolve("link/secret").await.is_err());
        // Creating a file through the link would also land outside.
        assert!(w.resolve("link/new.txt").await.is_err());
    }

    #[tokio::test]
    async fn read_roots_open_a_read_only_window_outside_the_workspace() {
        let inside = tempfile::tempdir().unwrap();
        let skills = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        std::fs::write(skills.path().join("SKILL.md"), "s").unwrap();
        std::fs::write(other.path().join("x"), "x").unwrap();
        let w = ws(inside.path(), false).await;
        let roots = [skills.path().to_path_buf()];

        let ok = skills.path().join("SKILL.md");
        assert!(
            w.resolve_for_read(ok.to_str().unwrap(), &roots)
                .await
                .is_ok()
        );
        assert!(w.resolve(ok.to_str().unwrap()).await.is_err());
        let no = other.path().join("x");
        assert!(
            w.resolve_for_read(no.to_str().unwrap(), &roots)
                .await
                .is_err()
        );
        // `..` out of the root does not escape it.
        let sneaky = skills.path().join("../x");
        assert!(
            w.resolve_for_read(sneaky.to_str().unwrap(), &roots)
                .await
                .is_err()
        );
    }
}
