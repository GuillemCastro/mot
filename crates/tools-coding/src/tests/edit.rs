use serde_json::{Value, json};

use super::{cfg, err_text, run};
use crate::edit::EditTool;
use crate::lines::anchor;
use crate::testutil::{ctx, tree};

fn a(n: usize, line: &str) -> String {
    anchor(n, line.as_bytes())
}

fn read_disk(dir: &tempfile::TempDir, name: &str) -> Vec<u8> {
    std::fs::read(dir.path().join(name)).unwrap()
}

async fn edit(dir: &tempfile::TempDir, input: Value) -> Result<String, mot_core::ToolError> {
    let (ctx, _rx) = ctx(dir.path());
    run(&EditTool::new(cfg()), &ctx, input).await
}

#[tokio::test]
async fn replaces_a_multi_line_range_and_returns_a_diff_with_fresh_anchors() {
    let dir = tree(&[("f.txt", "a\nb\nc\nd\ne\n")]);
    let out = edit(
        &dir,
        json!({
            "path": "f.txt",
            "start_anchor": a(2, "b"),
            "end_anchor": a(4, "d"),
            "replacement": "X\nY"
        }),
    )
    .await
    .unwrap();

    assert_eq!(read_disk(&dir, "f.txt"), b"a\nX\nY\ne\n");
    assert!(
        out.starts_with("Replaced lines 2-4 of f.txt with 2 line(s)"),
        "{out}"
    );
    assert!(out.contains("@@ -1,5 +1,4 @@"), "{out}");
    for l in ["-b", "-c", "-d", "+X", "+Y", " a", " e"] {
        assert!(out.lines().any(|x| x == l), "missing {l:?} in:\n{out}");
    }
    // Fresh anchors for the new lines, usable for a follow-up edit.
    assert!(out.contains(&format!("{} | X", a(2, "X"))), "{out}");
    assert!(out.contains(&format!("{} | Y", a(3, "Y"))), "{out}");
    assert!(out.contains("moved by -1"), "{out}");
}

#[tokio::test]
async fn single_line_edit_defaults_end_anchor_to_start() {
    let dir = tree(&[("f.txt", "one\ntwo\nthree\n")]);
    let out = edit(
        &dir,
        json!({"path": "f.txt", "start_anchor": a(2, "two"), "replacement": "TWO"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"one\nTWO\nthree\n");
    assert!(out.contains("-two") && out.contains("+TWO"), "{out}");
    // Same line count: no "moved" warning.
    assert!(!out.contains("moved by"), "{out}");
}

#[tokio::test]
async fn result_anchors_neighbours_with_post_edit_line_numbers() {
    let dir = tree(&[("f.txt", "a\nb\nc\nd\ne\nf\n")]);
    let out = edit(
        &dir,
        json!({"path": "f.txt", "start_anchor": a(2, "b"), "end_anchor": a(3, "c"), "replacement": "X"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"a\nX\nd\ne\nf\n");
    // Before, new, and after lines carry their current numbers.
    for (n, l) in [(1, "a"), (2, "X"), (3, "d"), (4, "e"), (5, "f")] {
        assert!(
            out.contains(&format!("{} | {l}", a(n, l))),
            "{n} {l}:\n{out}"
        );
    }
}

#[tokio::test]
async fn deleting_lines_still_returns_neighbour_anchors() {
    let dir = tree(&[("f.txt", "a\nb\nc\n")]);
    let out = edit(
        &dir,
        json!({"path": "f.txt", "start_anchor": a(2, "b"), "replacement": ""}),
    )
    .await
    .unwrap();
    assert!(out.contains(&format!("{} | c", a(2, "c"))), "{out}");
}

#[tokio::test]
async fn stale_hash_is_rejected_without_touching_disk_and_returns_fresh_anchors() {
    let dir = tree(&[("f.txt", "alpha\nbeta\ngamma\n")]);
    let stale = a(2, "beta");
    // Someone changes line 2 after the model read the file.
    std::fs::write(dir.path().join("f.txt"), "alpha\nBETA CHANGED\ngamma\n").unwrap();
    let before = read_disk(&dir, "f.txt");

    let msg = err_text(
        edit(
            &dir,
            json!({"path": "f.txt", "start_anchor": stale, "replacement": "nope"}),
        )
        .await,
    );

    assert_eq!(read_disk(&dir, "f.txt"), before, "disk must be untouched");
    assert!(msg.contains("No changes were made"), "{msg}");
    assert!(
        msg.contains(&format!("start_anchor {stale} is stale")),
        "{msg}"
    );
    // The current lines, with their updated anchors, come back in the error.
    let fresh = a(2, "BETA CHANGED");
    assert!(msg.contains(&format!("{fresh} | BETA CHANGED")), "{msg}");
    assert!(msg.contains(&format!("{} | alpha", a(1, "alpha"))), "{msg}");
    assert!(msg.contains(&format!("{} | gamma", a(3, "gamma"))), "{msg}");

    // One-turn self-correction: retry with the anchor from the error.
    edit(
        &dir,
        json!({"path": "f.txt", "start_anchor": fresh, "replacement": "fixed"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"alpha\nfixed\ngamma\n");
}

#[tokio::test]
async fn stale_end_anchor_alone_blocks_the_whole_edit() {
    let dir = tree(&[("f.txt", "a\nb\nc\nd\n")]);
    let before = read_disk(&dir, "f.txt");
    let msg = err_text(
        edit(
            &dir,
            json!({
                "path": "f.txt",
                "start_anchor": a(1, "a"),
                "end_anchor": a(3, "WRONG"),
                "replacement": "x"
            }),
        )
        .await,
    );
    assert_eq!(read_disk(&dir, "f.txt"), before);
    assert!(
        msg.contains("end_anchor") && msg.contains("is stale"),
        "{msg}"
    );
    assert!(!msg.contains("start_anchor"), "start was valid: {msg}");
    assert!(msg.contains(&format!("{} | c", a(3, "c"))), "{msg}");
}

#[tokio::test]
async fn line_shift_makes_the_old_anchor_stale() {
    // A line inserted above moves "target" to line 3; the old 2:hash no longer matches.
    let dir = tree(&[("f.txt", "head\ntarget\n")]);
    let old = a(2, "target");
    std::fs::write(dir.path().join("f.txt"), "head\nnew line\ntarget\n").unwrap();
    let msg = err_text(
        edit(
            &dir,
            json!({"path": "f.txt", "start_anchor": old, "replacement": "x"}),
        )
        .await,
    );
    assert!(
        msg.contains(&format!("{} | target", a(3, "target"))),
        "{msg}"
    );
}

#[tokio::test]
async fn out_of_range_line_is_rejected_with_the_file_tail() {
    let dir = tree(&[("f.txt", "a\nb\nc\n")]);
    let before = read_disk(&dir, "f.txt");
    let msg = err_text(
        edit(
            &dir,
            json!({"path": "f.txt", "start_anchor": "99:abcd", "replacement": "x"}),
        )
        .await,
    );
    assert_eq!(read_disk(&dir, "f.txt"), before);
    assert!(
        msg.contains("out of range") && msg.contains("3 lines"),
        "{msg}"
    );
    assert!(msg.contains(&format!("{} | c", a(3, "c"))), "{msg}");
}

#[tokio::test]
async fn insert_after_adds_lines_and_removes_nothing() {
    let dir = tree(&[("f.txt", "a\nb\nc\n")]);
    let out = edit(
        &dir,
        json!({
            "path": "f.txt",
            "start_anchor": a(2, "b"),
            "replacement": "b2\nb3",
            "insert_after": true
        }),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"a\nb\nb2\nb3\nc\n");
    assert!(out.starts_with("Inserted 2 line(s) after line 2"), "{out}");
    assert!(out.contains("@@ -1,3 +1,5 @@"), "{out}");
    assert!(out.contains(&format!("{} | b2", a(3, "b2"))), "{out}");
}

#[tokio::test]
async fn empty_replacement_deletes_the_range() {
    let dir = tree(&[("f.txt", "a\nb\nc\nd\n")]);
    edit(
        &dir,
        json!({
            "path": "f.txt",
            "start_anchor": a(2, "b"),
            "end_anchor": a(3, "c"),
            "replacement": ""
        }),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"a\nd\n");
}

#[tokio::test]
async fn blank_line_replacement_and_trailing_newline_are_distinguished() {
    let dir = tree(&[("f.txt", "a\nb\nc\n")]);
    // "\n" is one empty line; "x\n" is just "x".
    edit(
        &dir,
        json!({"path": "f.txt", "start_anchor": a(2, "b"), "replacement": "\n"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"a\n\nc\n");
    edit(
        &dir,
        json!({"path": "f.txt", "start_anchor": a(2, ""), "replacement": "x\n"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"a\nx\nc\n");
}

#[tokio::test]
async fn crlf_files_keep_crlf_and_missing_final_newline_is_preserved() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("w.txt"), "a\r\nb\r\nc").unwrap();

    edit(
        &dir,
        json!({"path": "w.txt", "start_anchor": a(2, "b"), "replacement": "B1\nB2"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "w.txt"), b"a\r\nB1\r\nB2\r\nc");

    // Replacing the unterminated last line keeps it unterminated.
    edit(
        &dir,
        json!({"path": "w.txt", "start_anchor": a(4, "c"), "replacement": "C"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "w.txt"), b"a\r\nB1\r\nB2\r\nC");

    // Inserting after it adds the separator but no trailing newline.
    edit(
        &dir,
        json!({"path": "w.txt", "start_anchor": a(4, "C"), "replacement": "D", "insert_after": true}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "w.txt"), b"a\r\nB1\r\nB2\r\nC\r\nD");
}

#[tokio::test]
async fn identical_replacement_is_reported_as_no_change() {
    let dir = tree(&[("f.txt", "a\nb\n")]);
    let out = edit(
        &dir,
        json!({"path": "f.txt", "start_anchor": a(1, "a"), "replacement": "a"}),
    )
    .await
    .unwrap();
    assert!(out.starts_with("No changes"), "{out}");
}

#[tokio::test]
async fn malformed_anchors_and_ranges_are_invalid_input() {
    let dir = tree(&[("f.txt", "a\nb\nc\n")]);
    for (start, end, want) in [
        ("12", None, "line:hash"),
        ("0:abcd", None, "line:hash"),
        ("1:zzzz", None, "line:hash"),
        ("1:abc", None, "line:hash"),
        (&*a(3, "c"), Some(a(1, "a")), "before start_anchor"),
    ] {
        let mut input = json!({"path": "f.txt", "start_anchor": start, "replacement": "x"});
        if let Some(e) = end {
            input["end_anchor"] = json!(e);
        }
        let msg = err_text(edit(&dir, input).await);
        assert!(msg.contains(want), "{start}: {msg}");
    }
    assert_eq!(read_disk(&dir, "f.txt"), b"a\nb\nc\n");
}

#[tokio::test]
async fn pasted_read_line_is_accepted_as_an_anchor() {
    let dir = tree(&[("f.txt", "a\nb\n")]);
    let pasted = format!("{} | b", a(2, "b"));
    edit(
        &dir,
        json!({"path": "f.txt", "start_anchor": pasted, "replacement": "B"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"a\nB\n");
}

#[tokio::test]
async fn missing_binary_and_escaping_paths_are_rejected() {
    let dir = tree(&[("f.txt", "a\n")]);
    std::fs::write(dir.path().join("b.bin"), b"\0\0\0").unwrap();

    let msg = err_text(
        edit(
            &dir,
            json!({"path": "nope.txt", "start_anchor": "1:abcd", "replacement": "x"}),
        )
        .await,
    );
    assert!(msg.contains("no such file"), "{msg}");
    let msg = err_text(
        edit(
            &dir,
            json!({"path": "b.bin", "start_anchor": "1:abcd", "replacement": "x"}),
        )
        .await,
    );
    assert!(msg.contains("binary"), "{msg}");
    let msg = err_text(
        edit(
            &dir,
            json!({"path": "../x.txt", "start_anchor": "1:abcd", "replacement": "x"}),
        )
        .await,
    );
    assert!(msg.contains("outside the working directory"), "{msg}");
}

#[cfg(unix)]
#[tokio::test]
async fn edit_is_atomic_and_keeps_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tree(&[("run.sh", "#!/bin/sh\necho hi\n")]);
    let path = dir.path().join("run.sh");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();

    edit(
        &dir,
        json!({"path": "run.sh", "start_anchor": a(2, "echo hi"), "replacement": "echo bye"}),
    )
    .await
    .unwrap();

    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o755
    );
    let names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, ["run.sh"], "no temp files left behind");
}
