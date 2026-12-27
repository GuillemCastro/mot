use serde_json::json;

use super::{cfg, err_text, run};
use crate::grep::GrepTool;
use crate::lines::anchor;
use crate::read::ReadTool;
use crate::testutil::{ctx, tree};

async fn grep(
    dir: &tempfile::TempDir,
    input: serde_json::Value,
) -> Result<String, mot_core::ToolError> {
    let (ctx, _rx) = ctx(dir.path());
    run(&GrepTool::new(cfg()), &ctx, input).await
}

fn project() -> tempfile::TempDir {
    tree(&[
        (".gitignore", "ignored/\n*.log\n"),
        ("src/a.rs", "fn foo() {\n    let x = 1;\n}\n"),
        ("src/b.rs", "// foo again\nfn bar() { foo() }\n"),
        ("notes.txt", "Foo in notes\n"),
        ("ignored/c.rs", "fn foo() {}\n"),
        ("debug.log", "foo foo foo\n"),
        (".git/config", "foo = bar\n"),
        (".github/ci.yml", "run: foo\n"),
    ])
}

#[tokio::test]
async fn finds_matches_as_path_line_hash_and_respects_gitignore() {
    let dir = project();
    let out = grep(&dir, json!({"pattern": "foo"})).await.unwrap();

    let expected = [
        format!(
            ".github/ci.yml:1:{} | run: foo",
            &anchor(1, b"run: foo")[2..]
        ),
        format!(
            "src/a.rs:1:{} | fn foo() {{",
            &anchor(1, b"fn foo() {")[2..]
        ),
        format!(
            "src/b.rs:1:{} | // foo again",
            &anchor(1, b"// foo again")[2..]
        ),
        format!(
            "src/b.rs:2:{} | fn bar() {{ foo() }}",
            &anchor(2, b"fn bar() { foo() }")[2..]
        ),
    ];
    assert_eq!(out.lines().collect::<Vec<_>>(), expected, "\n{out}");
    // Excluded: .gitignore'd dir and glob, .git internals, and case-sensitive "Foo".
    for hidden in ["ignored/", "debug.log", ".git/", "notes.txt"] {
        assert!(!out.contains(hidden), "{hidden} leaked:\n{out}");
    }
}

#[tokio::test]
async fn line_hash_is_identical_to_what_read_reports() {
    let dir = tempfile::tempdir().unwrap();
    // Trailing whitespace, tabs, unicode, CRLF and an unterminated last line.
    std::fs::write(
        dir.path().join("lf.txt"),
        "needle  \n\tneedle ünï\nplain\nneedle",
    )
    .unwrap();
    std::fs::write(dir.path().join("crlf.txt"), "x\r\nneedle here\r\ny\r\n").unwrap();
    let (ctx, _rx) = ctx(dir.path());

    for file in ["lf.txt", "crlf.txt"] {
        let found = run(
            &GrepTool::new(cfg()),
            &ctx,
            json!({"pattern": "needle", "path": file}),
        )
        .await
        .unwrap();
        let read = run(&ReadTool::new(cfg()), &ctx, json!({"path": file}))
            .await
            .unwrap();
        let read_by_line: std::collections::HashMap<&str, &str> = read
            .lines()
            .filter_map(|l| l.split_once(" | "))
            .map(|(a, c)| (a.split_once(':').unwrap().0, c))
            .collect();
        let read_anchor: std::collections::HashMap<&str, &str> = read
            .lines()
            .filter_map(|l| l.split_once(" | "))
            .map(|(a, _)| (a.split_once(':').unwrap().0, a))
            .collect();

        assert!(found.lines().count() >= 1);
        for line in found.lines() {
            let (loc, content) = line.split_once(" | ").unwrap();
            let mut parts = loc.rsplitn(3, ':');
            let hash = parts.next().unwrap();
            let n = parts.next().unwrap();
            // Same `line:hash` anchor and same content as read printed.
            assert_eq!(format!("{n}:{hash}"), read_anchor[n], "{file}: {line}");
            assert_eq!(content, read_by_line[n], "{file}: {line}");
        }
    }
}

#[tokio::test]
async fn an_explicit_glob_never_resurrects_gitignored_files() {
    let dir = project();
    // debug.log matches *.log and contains "foo", but .gitignore excludes it.
    let out = grep(&dir, json!({"pattern": "foo", "glob": "*.log"}))
        .await
        .unwrap();
    assert_eq!(out, "No matches found.");
    let out = grep(&dir, json!({"pattern": "foo", "glob": "ignored/*.rs"}))
        .await
        .unwrap();
    assert_eq!(out, "No matches found.");
}

#[tokio::test]
async fn a_leading_bang_excludes_files_and_directories() {
    let dir = tree(&[
        (".gitignore", "ignored/\n"),
        ("a.js", "foo\n"),
        ("a.min.js", "foo\n"),
        ("ignored/c.js", "foo\n"),
        ("vendor/deep/b.js", "foo\n"),
    ]);
    // Excluding something else must not bring gitignored files back.
    for (glob, expected) in [
        ("!*.min.js", ["a.js", "vendor/deep/b.js"]),
        ("!vendor/", ["a.js", "a.min.js"]),
    ] {
        let out = grep(&dir, json!({"pattern": "foo", "glob": glob}))
            .await
            .unwrap();
        let files: Vec<&str> = out.lines().map(|l| l.split(':').next().unwrap()).collect();
        assert_eq!(files, expected, "{glob}");
    }
}

#[tokio::test]
async fn glob_and_path_filters_narrow_the_search() {
    let dir = project();
    let out = grep(&dir, json!({"pattern": "foo", "glob": "*.rs"}))
        .await
        .unwrap();
    assert!(out.lines().all(|l| l.starts_with("src/")), "{out}");
    assert_eq!(out.lines().count(), 3);

    let out = grep(&dir, json!({"pattern": "foo", "path": "src/b.rs"}))
        .await
        .unwrap();
    assert_eq!(out.lines().count(), 2);
    assert!(out.lines().all(|l| l.starts_with("src/b.rs:")));

    let out = grep(
        &dir,
        json!({"pattern": "foo", "path": "src", "glob": "a.*"}),
    )
    .await
    .unwrap();
    assert_eq!(out.lines().count(), 1, "{out}");
}

#[tokio::test]
async fn case_sensitivity_toggle() {
    let dir = project();
    let sensitive = grep(&dir, json!({"pattern": "foo in"})).await.unwrap();
    assert_eq!(sensitive, "No matches found.");
    let insensitive = grep(&dir, json!({"pattern": "foo in", "case_sensitive": false}))
        .await
        .unwrap();
    assert!(insensitive.starts_with("notes.txt:1:"), "{insensitive}");
}

#[tokio::test]
async fn max_results_caps_output_and_says_so() {
    let many: String = (0..50).map(|i| format!("hit {i}\n")).collect();
    let dir = tree(&[("a.txt", &many), ("b.txt", &many)]);

    let out = grep(&dir, json!({"pattern": "hit", "max_results": 7}))
        .await
        .unwrap();
    let (matches, note): (Vec<_>, Vec<_>) = out.lines().partition(|l| !l.starts_with('['));
    assert_eq!(matches.len(), 7, "{out}");
    assert_eq!(note.len(), 1);
    assert!(note[0].contains("stopped at 7"), "{out}");

    // Exactly at the cap is not truncation.
    let dir = tree(&[("a.txt", "hit\nhit\nhit\n")]);
    let out = grep(&dir, json!({"pattern": "hit", "max_results": 3}))
        .await
        .unwrap();
    assert_eq!(out.lines().count(), 3);
    assert!(!out.contains("stopped at"));
}

#[tokio::test]
async fn binary_files_are_skipped_and_no_match_is_reported_plainly() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.bin"), b"\0\0needle\0").unwrap();
    std::fs::write(dir.path().join("t.txt"), "needle\n").unwrap();
    let out = grep(&dir, json!({"pattern": "needle"})).await.unwrap();
    assert!(
        out.starts_with("t.txt:1:") && out.lines().count() == 1,
        "{out}"
    );
    assert_eq!(
        grep(&dir, json!({"pattern": "absent"})).await.unwrap(),
        "No matches found."
    );
}

#[tokio::test]
async fn regex_syntax_and_bad_patterns() {
    let dir = tree(&[("a.rs", "fn main() {}\nfn helper(x: u32) {}\nlet y = 5;\n")]);
    let out = grep(&dir, json!({"pattern": r"^fn \w+\(.*\)"}))
        .await
        .unwrap();
    assert_eq!(out.lines().count(), 2, "{out}");

    let msg = err_text(grep(&dir, json!({"pattern": "(unclosed"})).await);
    assert!(msg.contains("invalid regex"), "{msg}");
    let msg = err_text(grep(&dir, json!({"pattern": "a\nb"})).await);
    assert!(msg.contains("invalid regex"), "{msg}");
}

#[tokio::test]
async fn escaping_and_missing_paths_are_rejected() {
    let dir = tree(&[("a.txt", "x\n")]);
    let msg = err_text(grep(&dir, json!({"pattern": "x", "path": ".."})).await);
    assert!(msg.contains("outside the working directory"), "{msg}");
    let msg = err_text(grep(&dir, json!({"pattern": "x", "path": "nope"})).await);
    assert!(msg.contains("does not exist"), "{msg}");
}

#[tokio::test]
async fn cancelled_search_reports_cancellation() {
    let dir = tree(&[("a.txt", "x\n")]);
    let (ctx, _rx) = ctx(dir.path());
    ctx.cancel.cancel();
    let r = run(&GrepTool::new(cfg()), &ctx, json!({"pattern": "x"})).await;
    assert!(matches!(r, Err(mot_core::ToolError::Cancelled)), "{r:?}");
}

#[tokio::test]
async fn long_lines_show_the_match_and_a_column_that_read_accepts() {
    let line = format!("{}needle{}", "é".repeat(5000), "y".repeat(5000));
    let dir = tree(&[("a.txt", &line)]);
    let out = grep(&dir, json!({"pattern": "needle"})).await.unwrap();
    assert!(out.contains("needle") && out.len() < 700, "{out}");
    // The anchor still covers the whole line.
    assert!(out.contains(&anchor(1, line.as_bytes())), "{out}");

    let (_, rest) = out.split_once("[column ").unwrap();
    let (column, shown) = rest.split_once("] …").unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let input = json!({"path": "a.txt", "column": column.parse::<usize>().unwrap()});
    let read = run(&crate::ReadTool::new(cfg()), &ctx, input)
        .await
        .unwrap();
    let (_, text) = read.split_once(" | ").unwrap();
    assert!(text.starts_with(shown.split('…').next().unwrap()));
}

#[tokio::test]
async fn long_lines_count_the_matches_they_leave_out() {
    let gap = "x".repeat(1000);
    // The second match is close enough to be shown.
    let four = format!("{gap}needle needle{gap}needle{gap}needle\n");
    let two = format!("needle{gap}needle\n");
    let one = format!("needle{gap}\n");
    let dir = tree(&[("a.txt", &format!("{four}{two}{one}"))]);
    let out = grep(&dir, json!({"pattern": "needle"})).await.unwrap();
    let lines: Vec<&str> = out.lines().collect();
    assert!(
        lines[0].ends_with(" [+2 more matches on this line]"),
        "{out}"
    );
    assert!(lines[1].ends_with(" [+1 more match on this line]"), "{out}");
    assert!(lines[2].ends_with(" bytes]"), "{out}");
}

#[tokio::test]
async fn long_lines_do_not_hide_matches_in_other_files() {
    let long = format!("{}needle{}", "x".repeat(50_000), "x".repeat(50_000));
    let dir = tree(&[("a.js", &long), ("b.js", "needle\n"), ("c.js", &long)]);
    let out = grep(&dir, json!({"pattern": "needle"})).await.unwrap();
    assert!(out.len() < 2000, "{}", out.len());
    assert_eq!(out.matches("needle").count(), 3, "{out}");
}

#[tokio::test]
async fn read_roots_can_be_searched() {
    let work = tree(&[("a.txt", "a\n")]);
    let spill = tree(&[("bash-1.log", "line one\nneedle here\n")]);
    let (ctx, _rx) = ctx(work.path());
    let tool = GrepTool::new(std::sync::Arc::new(crate::CodingConfig {
        read_roots: vec![spill.path().to_path_buf()],
        ..crate::CodingConfig::default()
    }));
    let target = spill.path().join("bash-1.log");
    let input = json!({"pattern": "needle", "path": target.to_str().unwrap()});

    let out = run(&tool, &ctx, input.clone()).await.unwrap();
    assert!(out.contains("needle here"), "{out}");
    // Without the read root the path is outside the workspace.
    assert!(run(&GrepTool::new(cfg()), &ctx, input).await.is_err());
}

#[tokio::test]
async fn max_results_has_no_ceiling() {
    let dir = tree(&[("a.txt", &"hit\n".repeat(6000))]);
    let out = grep(&dir, json!({"pattern": "hit", "max_results": 10_000}))
        .await
        .unwrap();
    assert_eq!(out.lines().count(), 6000);
}
