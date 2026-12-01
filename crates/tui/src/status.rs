//! Status-bar helpers that read the working directory (no subprocesses).

use std::path::{Path, PathBuf};

/// Current git branch (or short commit for a detached HEAD) of the repository
/// containing `cwd`, found by reading `.git/HEAD` directly.
pub fn git_branch(cwd: &Path) -> Option<String> {
    let git = cwd
        .ancestors()
        .map(|d| d.join(".git"))
        .find(|p| p.exists())?;
    let git_dir = if git.is_file() {
        // Worktrees and submodules: `.git` is a file `gitdir: <path>`.
        let text = std::fs::read_to_string(&git).ok()?;
        let target = PathBuf::from(text.trim().strip_prefix("gitdir:")?.trim());
        if target.is_absolute() {
            target
        } else {
            git.parent()?.join(target)
        }
    } else {
        git
    };
    let head = std::fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let head = head.trim();
    match head.strip_prefix("ref:") {
        Some(r) => {
            let r = r.trim();
            Some(r.strip_prefix("refs/heads/").unwrap_or(r).to_string())
        }
        None => Some(head.chars().take(7).collect()),
    }
}

/// Last component of `cwd`, for the status bar.
pub fn dir_label(cwd: &Path) -> String {
    cwd.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| cwd.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_branch_from_head_even_from_a_subdirectory() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        std::fs::write(dir.path().join(".git/HEAD"), "ref: refs/heads/feat/tui\n").unwrap();
        std::fs::create_dir_all(dir.path().join("a/b")).unwrap();
        assert_eq!(
            git_branch(&dir.path().join("a/b")).as_deref(),
            Some("feat/tui")
        );
    }

    #[test]
    fn detached_head_shows_a_short_hash() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        std::fs::write(
            dir.path().join(".git/HEAD"),
            "0123456789abcdef0123456789abcdef01234567\n",
        )
        .unwrap();
        assert_eq!(git_branch(dir.path()).as_deref(), Some("0123456"));
    }

    #[test]
    fn gitdir_files_for_worktrees_are_followed() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real-git");
        std::fs::create_dir_all(&real).unwrap();
        std::fs::write(real.join("HEAD"), "ref: refs/heads/wt\n").unwrap();
        let wt = dir.path().join("wt");
        std::fs::create_dir_all(&wt).unwrap();
        std::fs::write(wt.join(".git"), format!("gitdir: {}\n", real.display())).unwrap();
        assert_eq!(git_branch(&wt).as_deref(), Some("wt"));
    }

    #[test]
    fn no_repository_means_no_branch() {
        let dir = tempfile::tempdir().unwrap();
        // The temp dir may itself live inside a repo on odd setups; only
        // assert when no ancestor has .git.
        if !dir.path().ancestors().any(|d| d.join(".git").exists()) {
            assert_eq!(git_branch(dir.path()), None);
        }
    }

    #[test]
    fn dir_label_is_the_last_component() {
        assert_eq!(dir_label(Path::new("/work/mot")), "mot");
        assert_eq!(dir_label(Path::new("/")), "/");
    }
}
