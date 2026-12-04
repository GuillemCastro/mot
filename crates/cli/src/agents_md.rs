//! Project instructions: `AGENTS.md` (or `CLAUDE.md`) files, loaded at startup
//! and sent to the model as one user message right after the system prompt.
//!
//! Load order, general to specific (the last file is the closest to the CWD):
//! 1. `~/.agents/AGENTS.md`, always.
//! 2. Every directory from `$HOME` down to `$CWD`. When the CWD is not under
//!    `$HOME`, from the directory holding `.git` down to `$CWD`, or just
//!    `$CWD` when there is none.
//!
//! In each directory `AGENTS.md` wins; `CLAUDE.md` is read only when
//! `AGENTS.md` does not exist there.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use mot_core::Message;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentsFile {
    pub path: PathBuf,
    pub text: String,
}

/// The instructions message for `cwd`, or `None` when no file applies.
pub fn project_message(cwd: &Path) -> Option<Message> {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from);
    message(&load(cwd, home.as_deref()))
}

/// One user message holding every file in order; `None` for no files.
pub fn message(files: &[AgentsFile]) -> Option<Message> {
    if files.is_empty() {
        return None;
    }
    let mut body = String::from(
        "Project instructions from AGENTS.md files, ordered from general to specific. \
         Later files take precedence over earlier ones.",
    );
    for f in files {
        body.push_str(&format!(
            "\n\n<agents-md path=\"{}\">\n{}\n</agents-md>",
            f.path.display(),
            f.text.trim_end()
        ));
    }
    Some(Message::project_context(&body))
}

/// Read the applicable files, general to specific. Unreadable files are
/// reported on stderr and skipped; missing and blank ones are skipped silently.
pub fn load(cwd: &Path, home: Option<&Path>) -> Vec<AgentsFile> {
    let mut files = Vec::new();
    if let Some(home) = home {
        push(&mut files, read(&home.join(".agents").join("AGENTS.md")));
    }
    for dir in directories(cwd, home) {
        match read(&dir.join("AGENTS.md")) {
            Err(e) if e.kind() == ErrorKind::NotFound => {
                push(&mut files, read(&dir.join("CLAUDE.md")));
            }
            found => push(&mut files, found),
        }
    }
    files
}

/// Directories to check, outermost first, ending at `cwd`.
fn directories(cwd: &Path, home: Option<&Path>) -> Vec<PathBuf> {
    let root = match home {
        Some(home) if cwd.starts_with(home) => Some(home),
        _ => cwd.ancestors().find(|dir| dir.join(".git").exists()),
    };
    let mut dirs: Vec<PathBuf> = cwd
        .ancestors()
        .take_while(|dir| root.is_none_or(|root| dir.starts_with(root)))
        .map(Path::to_path_buf)
        .collect();
    if root.is_none() {
        dirs.truncate(1); // no boundary known: only the CWD itself
    }
    dirs.reverse();
    dirs
}

fn read(path: &Path) -> std::io::Result<(PathBuf, String)> {
    std::fs::read_to_string(path).map(|text| (path.to_path_buf(), text))
}

fn push(files: &mut Vec<AgentsFile>, result: std::io::Result<(PathBuf, String)>) {
    match result {
        Ok((path, text)) if !text.trim().is_empty() => files.push(AgentsFile { path, text }),
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => eprintln!("mot: warning: cannot read instructions file: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write(path: &Path, text: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn paths(files: &[AgentsFile], base: &Path) -> Vec<String> {
        files
            .iter()
            .map(|f| f.path.strip_prefix(base).unwrap().display().to_string())
            .collect()
    }

    #[test]
    fn under_home_loads_home_agents_dir_then_every_level_down_to_cwd() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let cwd = home.join("repos/mot/crates");
        write(&home.join(".agents/AGENTS.md"), "global");
        write(&home.join("AGENTS.md"), "home");
        write(&home.join("repos/AGENTS.md"), "repos");
        write(&home.join("repos/mot/AGENTS.md"), "repo");
        fs::create_dir_all(&cwd).unwrap();
        // Above $HOME is never read.
        write(&tmp.path().join("AGENTS.md"), "above home");

        let files = load(&cwd, Some(&home));
        assert_eq!(
            paths(&files, &home),
            [
                ".agents/AGENTS.md",
                "AGENTS.md",
                "repos/AGENTS.md",
                "repos/mot/AGENTS.md"
            ]
        );
    }

    #[test]
    fn claude_md_is_a_fallback_only_where_agents_md_is_absent() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let cwd = home.join("a/b");
        write(&home.join("CLAUDE.md"), "home claude");
        write(&home.join("a/AGENTS.md"), "a agents");
        write(&home.join("a/CLAUDE.md"), "a claude");
        write(&home.join("a/b/CLAUDE.md"), "b claude");
        // The fallback does not apply to ~/.agents.
        write(&home.join(".agents/CLAUDE.md"), "ignored");

        let files = load(&cwd, Some(&home));
        assert_eq!(
            paths(&files, &home),
            ["CLAUDE.md", "a/AGENTS.md", "a/b/CLAUDE.md"]
        );
        assert!(files.iter().all(|f| !f.text.contains("a claude")));
    }

    #[test]
    fn an_empty_agents_md_does_not_fall_back_to_claude_md() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        write(&home.join("AGENTS.md"), "  \n");
        write(&home.join("CLAUDE.md"), "claude");
        assert!(load(&home, Some(&home)).is_empty());
    }

    #[test]
    fn outside_home_starts_at_the_git_root_but_still_reads_dot_agents() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let repo = tmp.path().join("work/repo");
        let cwd = repo.join("sub/dir");
        write(&home.join(".agents/AGENTS.md"), "global");
        write(&home.join("AGENTS.md"), "home, must be skipped");
        write(&tmp.path().join("work/AGENTS.md"), "above the repo");
        fs::create_dir_all(repo.join(".git")).unwrap();
        write(&repo.join("AGENTS.md"), "repo");
        write(&repo.join("sub/dir/AGENTS.md"), "cwd");

        let files = load(&cwd, Some(&home));
        let texts: Vec<_> = files.iter().map(|f| f.text.as_str()).collect();
        assert_eq!(texts, ["global", "repo", "cwd"]);
    }

    #[test]
    fn outside_home_without_git_reads_only_the_cwd() {
        let tmp = tempfile::tempdir().unwrap();
        let cwd = tmp.path().join("plain/dir");
        write(&tmp.path().join("plain/AGENTS.md"), "parent");
        write(&cwd.join("AGENTS.md"), "cwd");

        let files = load(&cwd, Some(&tmp.path().join("home")));
        assert_eq!(paths(&files, tmp.path()), ["plain/dir/AGENTS.md"]);
    }

    #[test]
    fn message_holds_every_file_in_order_as_one_project_context() {
        assert!(message(&[]).is_none());
        let files = [
            AgentsFile {
                path: "/a/AGENTS.md".into(),
                text: "first\n".into(),
            },
            AgentsFile {
                path: "/a/b/AGENTS.md".into(),
                text: "second".into(),
            },
        ];
        let m = message(&files).unwrap();
        assert!(m.is_project_context());
        let text = m.text_content();
        let first = text.find("<agents-md path=\"/a/AGENTS.md\">\nfirst\n</agents-md>");
        let second = text.find("<agents-md path=\"/a/b/AGENTS.md\">\nsecond\n</agents-md>");
        assert!(
            first.is_some() && second.is_some() && first < second,
            "{text}"
        );
    }
}
