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
            "anchors": [a(2, "b"), a(3, "c"), a(4, "d")],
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
async fn one_anchor_edits_one_line() {
    let dir = tree(&[("f.txt", "one\ntwo\nthree\n")]);
    let out = edit(
        &dir,
        json!({"path": "f.txt", "anchors": [a(2, "two")], "replacement": "TWO"}),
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
        json!({"path": "f.txt", "anchors": [a(2, "b"), a(3, "c")], "replacement": "X"}),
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
        json!({"path": "f.txt", "anchors": [a(2, "b")], "replacement": ""}),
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
            json!({"path": "f.txt", "anchors": [stale], "replacement": "nope"}),
        )
        .await,
    );

    assert_eq!(read_disk(&dir, "f.txt"), before, "disk must be untouched");
    assert!(msg.contains("No changes were made"), "{msg}");
    assert!(msg.contains(&format!("anchor {stale} is stale")), "{msg}");
    // The current lines, with their updated anchors, come back in the error.
    let fresh = a(2, "BETA CHANGED");
    assert!(msg.contains(&format!("{fresh} | BETA CHANGED")), "{msg}");
    assert!(msg.contains(&format!("{} | alpha", a(1, "alpha"))), "{msg}");
    assert!(msg.contains(&format!("{} | gamma", a(3, "gamma"))), "{msg}");

    // One-turn self-correction: retry with the anchor from the error.
    edit(
        &dir,
        json!({"path": "f.txt", "anchors": [fresh], "replacement": "fixed"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"alpha\nfixed\ngamma\n");
}

#[tokio::test]
async fn stale_last_anchor_alone_blocks_the_whole_edit() {
    let dir = tree(&[("f.txt", "a\nb\nc\nd\n")]);
    let before = read_disk(&dir, "f.txt");
    let msg = err_text(
        edit(
            &dir,
            json!({
                "path": "f.txt",
                "anchors": [a(1, "a"), a(2, "b"), a(3, "WRONG")],
                "replacement": "x"
            }),
        )
        .await,
    );
    assert_eq!(read_disk(&dir, "f.txt"), before);
    assert!(
        msg.contains(&format!("anchor {} is stale", a(3, "WRONG"))),
        "{msg}"
    );
    assert_eq!(
        msg.matches("is stale").count(),
        1,
        "others were valid: {msg}"
    );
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
            json!({"path": "f.txt", "anchors": [old], "replacement": "x"}),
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
            json!({"path": "f.txt", "anchors": ["99:abcd"], "replacement": "x"}),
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
            "anchors": [a(2, "b")],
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
            "anchors": [a(2, "b"), a(3, "c")],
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
        json!({"path": "f.txt", "anchors": [a(2, "b")], "replacement": "\n"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"a\n\nc\n");
    edit(
        &dir,
        json!({"path": "f.txt", "anchors": [a(2, "")], "replacement": "x\n"}),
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
        json!({"path": "w.txt", "anchors": [a(2, "b")], "replacement": "B1\nB2"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "w.txt"), b"a\r\nB1\r\nB2\r\nc");

    // Replacing the unterminated last line keeps it unterminated.
    edit(
        &dir,
        json!({"path": "w.txt", "anchors": [a(4, "c")], "replacement": "C"}),
    )
    .await
    .unwrap();
    assert_eq!(read_disk(&dir, "w.txt"), b"a\r\nB1\r\nB2\r\nC");

    // Inserting after it adds the separator but no trailing newline.
    edit(
        &dir,
        json!({"path": "w.txt", "anchors": [a(4, "C")], "replacement": "D", "insert_after": true}),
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
        json!({"path": "f.txt", "anchors": [a(1, "a")], "replacement": "a"}),
    )
    .await
    .unwrap();
    assert!(out.starts_with("No changes"), "{out}");
}

#[tokio::test]
async fn malformed_anchors_and_ranges_are_invalid_input() {
    let dir = tree(&[("f.txt", "a\nb\nc\n")]);
    let (l1, l2, l3) = (a(1, "a"), a(2, "b"), a(3, "c"));
    for (anchors, want) in [
        (json!(["12"]), "line:hash"),
        (json!(["0:abcd"]), "line:hash"),
        (json!(["1:zzzz"]), "line:hash"),
        (json!(["1:abc"]), "line:hash"),
        (json!([]), "at least one"),
        // Skipped, reversed and repeated lines.
        (
            json!([l1, l3]),
            "line 1 is followed by line 3. Read any lines",
        ),
        (json!([l2, l1]), "line 2 is followed by line 1"),
        (json!([l1, l1]), "line 1 is followed by line 1"),
    ] {
        let input = json!({"path": "f.txt", "anchors": anchors, "replacement": "x"});
        let msg = err_text(edit(&dir, input).await);
        assert!(msg.contains(want), "{anchors}: {msg}");
        // Re-reading only helps when lines were skipped.
        assert_eq!(
            msg.contains("Read any lines"),
            want.contains("Read any lines"),
            "{anchors}: {msg}"
        );
    }
    // The old field names must not be silently ignored.
    let input = json!({"path": "f.txt", "anchors": [l1], "end_anchor": l3, "replacement": "x"});
    let msg = err_text(edit(&dir, input).await);
    assert!(msg.contains("end_anchor"), "{msg}");

    let input = json!({
        "path": "f.txt", "anchors": [l1, l2], "replacement": "x", "insert_after": true
    });
    let msg = err_text(edit(&dir, input).await);
    assert!(msg.contains("insert_after takes one anchor"), "{msg}");
    assert_eq!(read_disk(&dir, "f.txt"), b"a\nb\nc\n");
}

#[tokio::test]
async fn pasted_read_line_is_accepted_as_an_anchor() {
    let dir = tree(&[("f.txt", "a\nb\n")]);
    let pasted = format!("{} | b", a(2, "b"));
    edit(
        &dir,
        json!({"path": "f.txt", "anchors": [pasted], "replacement": "B"}),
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
            json!({"path": "nope.txt", "anchors": ["1:abcd"], "replacement": "x"}),
        )
        .await,
    );
    assert!(msg.contains("no such file"), "{msg}");
    let msg = err_text(
        edit(
            &dir,
            json!({"path": "b.bin", "anchors": ["1:abcd"], "replacement": "x"}),
        )
        .await,
    );
    assert!(msg.contains("binary"), "{msg}");
    let msg = err_text(
        edit(
            &dir,
            json!({"path": "../x.txt", "anchors": ["1:abcd"], "replacement": "x"}),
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
        json!({"path": "run.sh", "anchors": [a(2, "echo hi")], "replacement": "echo bye"}),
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

const SNAPSHOT: &str = "header\nunique-start\nold-middle\nunique-end\nfooter\n";

/// Edit of lines 2-4 of `SNAPSHOT`, as a model that read it would send it.
fn range_edit(replacement: &str) -> Value {
    json!({
        "path": "f.txt",
        "anchors": [a(2, "unique-start"), a(3, "old-middle"), a(4, "unique-end")],
        "replacement": replacement
    })
}

#[tokio::test]
async fn interior_change_rejects_replacement_and_deletion_without_touching_disk() {
    let changed = SNAPSHOT.replace("old-middle", "human-change");
    for replacement in ["agent-change", ""] {
        let dir = tree(&[("f.txt", changed.as_str())]);
        let msg = err_text(edit(&dir, range_edit(replacement)).await);

        assert_eq!(read_disk(&dir, "f.txt"), changed.as_bytes());
        assert!(msg.contains("No changes were made"), "{msg}");
        let stale = a(3, "old-middle");
        assert!(msg.contains(&format!("anchor {stale} is stale")), "{msg}");
        for (n, l) in [(2, "unique-start"), (3, "human-change"), (4, "unique-end")] {
            assert!(msg.contains(&format!("{} | {l}", a(n, l))), "{msg}");
        }
    }
}

#[tokio::test]
async fn unchanged_range_is_editable() {
    let dir = tree(&[("f.txt", SNAPSHOT)]);
    edit(&dir, range_edit("agent-change")).await.unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"header\nagent-change\nfooter\n");
}

#[tokio::test]
async fn rejection_shows_the_whole_range_but_lists_few_stale_anchors() {
    let file: String = (1..=30).map(|n| format!("new {n}\n")).collect();
    let dir = tree(&[("f.txt", file.as_str())]);
    let anchors: Vec<_> = (5..=25).map(|n| a(n, &format!("old {n}"))).collect();
    let input = json!({"path": "f.txt", "anchors": anchors, "replacement": "x"});
    let msg = err_text(edit(&dir, input).await);

    assert_eq!(read_disk(&dir, "f.txt"), file.as_bytes());
    assert_eq!(msg.matches("is stale").count(), 5, "{msg}");
    assert!(msg.contains("16 more anchors"), "{msg}");
    for n in 5..=25 {
        let l = format!("new {n}");
        assert!(msg.contains(&format!("{} | {l}\n", a(n, &l))), "{msg}");
    }
}

#[tokio::test]
async fn multi_line_edit_covers_invalid_utf8() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("f.txt"), b"a\n\xe9\nc\nd\n").unwrap();
    let anchors = [a(1, "a"), anchor(2, b"\xe9"), a(3, "c")];
    let input = json!({"path": "f.txt", "anchors": anchors, "replacement": "x"});
    edit(&dir, input).await.unwrap();
    assert_eq!(read_disk(&dir, "f.txt"), b"x\nd\n");
}
