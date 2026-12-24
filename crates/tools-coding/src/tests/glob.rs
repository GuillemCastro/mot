use std::time::{Duration, SystemTime};

use serde_json::json;

use super::{cfg, err_text, run};
use crate::glob::GlobTool;
use crate::testutil::{ctx, tree};

async fn glob(
    dir: &tempfile::TempDir,
    input: serde_json::Value,
) -> Result<String, mot_core::ToolError> {
    let (ctx, _rx) = ctx(dir.path());
    run(&GlobTool::new(cfg()), &ctx, input).await
}

fn lines(s: &str) -> Vec<&str> {
    s.lines().collect()
}

fn project() -> tempfile::TempDir {
    tree(&[
        (".gitignore", "target/\n*.log\n"),
        ("Cargo.toml", ""),
        ("src/main.rs", ""),
        ("src/lib.rs", ""),
        ("src/util/mod.rs", ""),
        ("tests/it.rs", ""),
        ("target/debug/out.rs", ""),
        ("run.log", ""),
        (".git/HEAD", ""),
        (".github/ci.yml", ""),
    ])
}

#[tokio::test]
async fn pattern_filters_files_and_gitignore_is_honored() {
    let dir = project();
    let out = glob(&dir, json!({"pattern": "**/*.rs", "sort": "name"}))
        .await
        .unwrap();
    assert_eq!(
        lines(&out),
        [
            "src/lib.rs",
            "src/main.rs",
            "src/util/mod.rs",
            "tests/it.rs"
        ],
        "target/ is gitignored"
    );

    // Rooted pattern, only direct children of src.
    let out = glob(&dir, json!({"pattern": "src/*.rs", "sort": "name"}))
        .await
        .unwrap();
    assert_eq!(lines(&out), ["src/lib.rs", "src/main.rs"]);

    // Ignored by *.log even when asked for explicitly; hidden dirs are searched, .git is not.
    assert_eq!(
        glob(&dir, json!({"pattern": "*.log"})).await.unwrap(),
        "No files matched."
    );
    let out = glob(&dir, json!({"pattern": "**/*", "sort": "name"}))
        .await
        .unwrap();
    assert!(out.contains(".github/ci.yml"), "{out}");
    assert!(!out.contains(".git/"), "{out}");
    assert!(
        !out.contains("target/") && !out.contains("run.log"),
        "{out}"
    );
}

#[tokio::test]
async fn a_leading_bang_lists_everything_else() {
    let dir = project();
    let out = glob(&dir, json!({"pattern": "!*.rs", "sort": "name"}))
        .await
        .unwrap();
    assert_eq!(
        lines(&out),
        [".github/ci.yml", ".gitignore", "Cargo.toml"],
        "gitignored files stay hidden"
    );
}

#[tokio::test]
async fn directories_are_not_listed_and_path_scopes_the_search() {
    let dir = project();
    let out = glob(&dir, json!({"pattern": "*", "path": "src", "sort": "name"}))
        .await
        .unwrap();
    assert_eq!(
        lines(&out),
        ["src/lib.rs", "src/main.rs", "src/util/mod.rs"]
    );
}

#[tokio::test]
async fn default_order_is_newest_modified_first_and_name_is_lexicographic() {
    let dir = tree(&[("a.txt", ""), ("b.txt", ""), ("c.txt", "")]);
    let now = SystemTime::now();
    for (name, age_secs) in [("a.txt", 300), ("b.txt", 100), ("c.txt", 200)] {
        let f = std::fs::File::options()
            .write(true)
            .open(dir.path().join(name))
            .unwrap();
        f.set_modified(now - Duration::from_secs(age_secs)).unwrap();
    }

    let out = glob(&dir, json!({"pattern": "*.txt"})).await.unwrap();
    assert_eq!(lines(&out), ["b.txt", "c.txt", "a.txt"]);
    let out = glob(&dir, json!({"pattern": "*.txt", "sort": "modified"}))
        .await
        .unwrap();
    assert_eq!(lines(&out), ["b.txt", "c.txt", "a.txt"]);
    let out = glob(&dir, json!({"pattern": "*.txt", "sort": "name"}))
        .await
        .unwrap();
    assert_eq!(lines(&out), ["a.txt", "b.txt", "c.txt"]);
}

#[tokio::test]
async fn max_results_truncates_with_a_count() {
    let files: Vec<(String, &str)> = (0..10).map(|i| (format!("f{i}.txt"), "")).collect();
    let refs: Vec<(&str, &str)> = files.iter().map(|(n, c)| (n.as_str(), *c)).collect();
    let dir = tree(&refs);
    let out = glob(
        &dir,
        json!({"pattern": "*.txt", "sort": "name", "max_results": 4}),
    )
    .await
    .unwrap();
    assert_eq!(
        lines(&out),
        [
            "f0.txt",
            "f1.txt",
            "f2.txt",
            "f3.txt",
            "[6 more files not shown]"
        ]
    );
}

#[tokio::test]
async fn bad_arguments_and_escaping_paths_are_rejected() {
    let dir = project();
    let msg = err_text(glob(&dir, json!({"pattern": "*.rs", "sort": "size"})).await);
    assert!(msg.contains("sort must be"), "{msg}");
    let msg = err_text(glob(&dir, json!({"pattern": "  "})).await);
    assert!(msg.contains("must not be empty"), "{msg}");
    let msg = err_text(glob(&dir, json!({"pattern": "*", "path": "../"})).await);
    assert!(msg.contains("outside the working directory"), "{msg}");
    let msg = err_text(glob(&dir, json!({"pattern": "*", "path": "missing"})).await);
    assert!(msg.contains("does not exist"), "{msg}");
}

#[tokio::test]
async fn size_limit_cuts_the_listing_and_counts_the_rest() {
    let names: Vec<String> = (0..250)
        .map(|i| format!("{i:03}{}.txt", "n".repeat(200)))
        .collect();
    let files: Vec<(&str, &str)> = names.iter().map(|n| (n.as_str(), "")).collect();
    let dir = tree(&files);
    let out = glob(&dir, json!({"pattern": "*.txt", "sort": "name"}))
        .await
        .unwrap();

    assert!(out.len() < 34 * 1024, "{} bytes", out.len());
    let all = lines(&out);
    let shown = all.len() - 1;
    let hidden: usize = all[shown]
        .trim_start_matches('[')
        .split(' ')
        .next()
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("unexpected note {:?}", all[shown]));
    assert!(shown < 200, "{shown}");
    assert_eq!(shown + hidden, 250);
}
