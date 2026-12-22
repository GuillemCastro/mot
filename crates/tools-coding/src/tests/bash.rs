use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use mot_core::{AgentEvent, Tool, ToolError};
use serde_json::json;

use super::{cfg, err_text, run};
use crate::CodingConfig;
use crate::bash::BashTool;
use crate::testutil::ctx;

fn tool_with(config: CodingConfig) -> BashTool {
    BashTool::new(Arc::new(config))
}

async fn wait_for_pid(file: &Path) -> i32 {
    for _ in 0..200 {
        let pid = std::fs::read_to_string(file)
            .ok()
            .and_then(|s| s.trim().parse().ok());
        if let Some(pid) = pid {
            return pid;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("pid file {} never appeared", file.display());
}

/// Dead, or an unreaped zombie (which no longer runs).
fn is_dead(pid: i32) -> bool {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Err(_) => true,
        Ok(stat) => stat
            .rsplit(')')
            .next()
            .is_some_and(|rest| rest.trim_start().starts_with('Z')),
    }
}

async fn assert_dies(pid: i32) {
    for _ in 0..120 {
        if is_dead(pid) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("process {pid} is still alive");
}

/// `sleep` in the background (grandchild of the tool) plus one in the foreground.
fn spawn_sleepers(pidfile: &Path) -> String {
    format!("sleep 300 & echo $! > {}; sleep 300", pidfile.display())
}

#[tokio::test]
async fn captures_stdout_and_stderr_in_the_order_produced() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let out = run(
        &BashTool::new(cfg()),
        &ctx,
        json!({"command": "echo one; echo two >&2; echo three"}),
    )
    .await
    .unwrap();
    assert_eq!(out, "one\ntwo\nthree\n");
}

#[tokio::test]
async fn runs_in_ctx_cwd_and_reports_no_output() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let tool = BashTool::new(cfg());
    let out = run(&tool, &ctx, json!({"command": "pwd"})).await.unwrap();
    assert_eq!(
        out.trim(),
        std::fs::canonicalize(dir.path()).unwrap().to_str().unwrap()
    );
    assert_eq!(
        run(&tool, &ctx, json!({"command": "true"})).await.unwrap(),
        "(no output)"
    );
}

#[tokio::test]
async fn reports_output_while_the_command_is_still_running() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, mut rx) = ctx(dir.path());
    let tool = BashTool::new(cfg());
    // The command cannot finish until its first line has been reported.
    let command = "echo one; while [ ! -e go ]; do sleep 0.02; done; echo two";
    let release = async {
        let event = rx.recv().await.unwrap();
        std::fs::write(dir.path().join("go"), "").unwrap();
        event
    };
    let (out, event) = tokio::join!(
        run(&tool, &ctx, json!({"command": command, "timeout_secs": 10})),
        release
    );
    assert_eq!(out.unwrap(), "one\ntwo\n");
    assert!(
        matches!(&event, AgentEvent::ToolProgress { id, output } if id == "test" && output == "one\n"),
        "{event:?}"
    );
}

#[tokio::test]
async fn nonzero_exit_is_an_error_that_keeps_the_output() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let msg = err_text(
        run(
            &BashTool::new(cfg()),
            &ctx,
            json!({"command": "echo hi; exit 3"}),
        )
        .await,
    );
    assert_eq!(msg, "hi\n[exit code 3]");
    let msg = err_text(
        run(
            &BashTool::new(cfg()),
            &ctx,
            json!({"command": "kill -9 $$"}),
        )
        .await,
    );
    assert!(msg.contains("killed by signal 9"), "{msg}");
}

#[tokio::test]
async fn stdin_is_closed_so_prompting_commands_do_not_hang() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let out = run(
        &BashTool::new(cfg()),
        &ctx,
        json!({"command": "cat; echo eof"}),
    )
    .await
    .unwrap();
    assert_eq!(out, "eof\n");
}

#[tokio::test]
async fn timeout_kills_the_whole_process_group() {
    let dir = tempfile::tempdir().unwrap();
    let pidfile = dir.path().join("pid");
    let (ctx, _rx) = ctx(dir.path());
    let started = Instant::now();

    let msg = err_text(
        run(
            &BashTool::new(cfg()),
            &ctx,
            json!({"command": format!("echo started; {}", spawn_sleepers(&pidfile)), "timeout_secs": 1}),
        )
        .await,
    );

    assert!(started.elapsed() < Duration::from_secs(10));
    assert!(msg.starts_with("started\n"), "{msg}");
    assert!(msg.contains("timed out after 1s"), "{msg}");
    assert_dies(wait_for_pid(&pidfile).await).await;
}

#[tokio::test]
async fn configured_default_timeout_applies() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let tool = tool_with(CodingConfig {
        bash_timeout: Duration::from_millis(300),
        ..CodingConfig::default()
    });
    let started = Instant::now();
    let msg = err_text(run(&tool, &ctx, json!({"command": "sleep 30"})).await);
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(msg.contains("timed out"), "{msg}");
}

#[tokio::test]
async fn cancellation_kills_the_process_group_and_reports_cancelled() {
    let dir = tempfile::tempdir().unwrap();
    let pidfile = dir.path().join("pid");
    let (ctx, _rx) = ctx(dir.path());
    let cancel = ctx.cancel.clone();
    let command = spawn_sleepers(&pidfile);

    let task = tokio::spawn(async move {
        BashTool::new(cfg())
            .execute(json!({ "command": command }), &ctx)
            .await
    });
    let pid = wait_for_pid(&pidfile).await;
    cancel.cancel();

    let result = task.await.unwrap();
    assert!(matches!(result, Err(ToolError::Cancelled)), "{result:?}");
    assert_dies(pid).await;
}

#[tokio::test]
async fn dropping_the_call_kills_the_process_group_too() {
    // The agent loop drops the tool future when the run is cancelled.
    let dir = tempfile::tempdir().unwrap();
    let pidfile = dir.path().join("pid");
    let (ctx, _rx) = ctx(dir.path());
    let tool = BashTool::new(cfg());
    let command = spawn_sleepers(&pidfile);

    let pid = {
        let call = run(&tool, &ctx, json!({ "command": command }));
        tokio::pin!(call);
        tokio::select! {
            _ = &mut call => panic!("sleepers finished"),
            pid = wait_for_pid(&pidfile) => pid,
        }
        // `call` is dropped here.
    };
    assert_dies(pid).await;
}

#[tokio::test]
async fn background_children_holding_the_pipe_do_not_block_return() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let started = Instant::now();
    let out = run(
        &BashTool::new(cfg()),
        &ctx,
        json!({"command": "sleep 3 & echo launched"}),
    )
    .await
    .unwrap();
    assert_eq!(out, "launched\n");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "waited for the background job"
    );
}

#[tokio::test]
async fn oversized_output_keeps_the_tail_with_a_notice() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let tool = tool_with(CodingConfig {
        bash_max_output: 200,
        ..CodingConfig::default()
    });
    let out = run(&tool, &ctx, json!({"command": "seq 1 20000"}))
        .await
        .unwrap();

    let mut lines = out.lines();
    let notice = lines.next().unwrap();
    // Total seq output is 108,894 bytes.
    assert!(
        notice.starts_with("[output truncated: showing the last "),
        "{notice}"
    );
    assert!(notice.ends_with(" of 108894 bytes]"), "{notice}");
    // No spill dir configured: nothing to point at.
    assert!(!notice.contains("full output"), "{notice}");
    // The kept part starts on a whole line and ends with the command's end.
    assert!(lines.next().unwrap().parse::<u32>().is_ok(), "{out}");
    assert!(out.trim_end().ends_with("19999\n20000"), "{out}");
    assert!(out.len() < 400, "{} bytes", out.len());
}

#[tokio::test]
async fn oversized_output_is_saved_in_full_to_the_spill_dir() {
    let dir = tempfile::tempdir().unwrap();
    let spill_dir = dir.path().join("spill");
    let (ctx, _rx) = ctx(dir.path());
    let tool = tool_with(CodingConfig {
        bash_max_output: 200,
        bash_spill_dir: Some(spill_dir.clone()),
        ..CodingConfig::default()
    });
    let out = run(&tool, &ctx, json!({"command": "seq 1 20000"}))
        .await
        .unwrap();

    let notice = out.lines().next().unwrap();
    let path = notice
        .split("full output: ")
        .nth(1)
        .unwrap_or_else(|| panic!("no spill path in {notice}"))
        .trim_end_matches(']');
    assert!(Path::new(path).starts_with(&spill_dir), "{path}");
    let saved = std::fs::read_to_string(path).unwrap();
    let expected: String = (1..=20000).map(|i| format!("{i}\n")).collect();
    assert_eq!(saved, expected);
}

#[tokio::test]
async fn output_under_the_cap_creates_no_spill_file() {
    let dir = tempfile::tempdir().unwrap();
    let spill_dir = dir.path().join("spill");
    let (ctx, _rx) = ctx(dir.path());
    let tool = tool_with(CodingConfig {
        bash_spill_dir: Some(spill_dir.clone()),
        ..CodingConfig::default()
    });
    let out = run(&tool, &ctx, json!({"command": "seq 1 10"}))
        .await
        .unwrap();
    assert_eq!(out.lines().count(), 10);
    assert!(!spill_dir.exists());
}

#[tokio::test]
async fn output_under_the_cap_is_untouched() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let out = run(
        &BashTool::new(cfg()),
        &ctx,
        json!({"command": "seq 1 1000"}),
    )
    .await
    .unwrap();
    assert_eq!(out.lines().count(), 1000);
    assert!(!out.contains("truncated"));
}

#[tokio::test]
async fn empty_command_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let msg = err_text(run(&BashTool::new(cfg()), &ctx, json!({"command": "  "})).await);
    assert!(msg.contains("must not be empty"), "{msg}");
}
