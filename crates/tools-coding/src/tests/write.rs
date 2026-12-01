use serde_json::json;

use super::{cfg, err_text, run};
use crate::testutil::{ctx, tree};
use crate::write::WriteTool;

#[tokio::test]
async fn creates_files_and_missing_parent_directories() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let out = run(
        &WriteTool::new(cfg()),
        &ctx,
        json!({"path": "a/b/c.txt", "content": "one\ntwo\n"}),
    )
    .await
    .unwrap();
    assert_eq!(out, "Created a/b/c.txt (2 lines, 8 bytes)");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a/b/c.txt")).unwrap(),
        "one\ntwo\n"
    );
}

#[tokio::test]
async fn overwrites_atomically_without_leaving_temp_files() {
    let dir = tree(&[("f.txt", "old content that is longer\n")]);
    let (ctx, _rx) = ctx(dir.path());
    let out = run(
        &WriteTool::new(cfg()),
        &ctx,
        json!({"path": "f.txt", "content": "new"}),
    )
    .await
    .unwrap();
    assert_eq!(out, "Overwrote f.txt (1 lines, 3 bytes)");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("f.txt")).unwrap(),
        "new"
    );
    let names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, ["f.txt"]);
}

#[cfg(unix)]
#[tokio::test]
async fn overwrite_keeps_file_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tree(&[("run.sh", "old\n")]);
    let path = dir.path().join("run.sh");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o750)).unwrap();
    let (ctx, _rx) = ctx(dir.path());
    run(
        &WriteTool::new(cfg()),
        &ctx,
        json!({"path": "run.sh", "content": "new\n"}),
    )
    .await
    .unwrap();
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o750
    );
}

#[tokio::test]
async fn empty_content_creates_an_empty_file() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let out = run(
        &WriteTool::new(cfg()),
        &ctx,
        json!({"path": "e", "content": ""}),
    )
    .await
    .unwrap();
    assert_eq!(out, "Created e (0 lines, 0 bytes)");
}

#[tokio::test]
async fn directories_and_escaping_paths_are_rejected() {
    let dir = tree(&[("src/a.rs", "x\n")]);
    let (ctx, _rx) = ctx(dir.path());
    let tool = WriteTool::new(cfg());

    let msg = err_text(run(&tool, &ctx, json!({"path": "src", "content": "x"})).await);
    assert!(msg.contains("is a directory"), "{msg}");

    for bad in [
        "../escape.txt",
        "/tmp/mot-should-not-exist.txt",
        "src/../../escape.txt",
    ] {
        let msg = err_text(run(&tool, &ctx, json!({"path": bad, "content": "x"})).await);
        assert!(
            msg.contains("outside the working directory"),
            "{bad}: {msg}"
        );
    }
    assert!(!dir.path().parent().unwrap().join("escape.txt").exists());
}
