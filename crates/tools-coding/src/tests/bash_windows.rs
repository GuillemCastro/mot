use std::time::{Duration, Instant};

use serde_json::json;

use super::{cfg, err_text, run};
use crate::bash::BashTool;
use crate::testutil::ctx;

#[tokio::test]
async fn runs_powershell_and_combines_streams() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let out = run(
        &BashTool::new(cfg()),
        &ctx,
        json!({"command": "Write-Output one; [Console]::Error.WriteLine('two'); Write-Output three"}),
    )
    .await
    .unwrap();
    let lines: Vec<&str> = out.lines().map(str::trim).collect();
    assert_eq!(lines, ["one", "two", "three"]);
}

#[tokio::test]
async fn nonzero_exit_is_an_error_that_keeps_the_output() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let msg = err_text(
        run(
            &BashTool::new(cfg()),
            &ctx,
            json!({"command": "Write-Output hi; exit 3"}),
        )
        .await,
    );
    assert!(msg.starts_with("hi"), "{msg}");
    assert!(msg.ends_with("[exit code 3]"), "{msg}");
}

#[tokio::test]
async fn timeout_kills_the_shell() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let started = Instant::now();
    let msg = err_text(
        run(
            &BashTool::new(cfg()),
            &ctx,
            json!({"command": "Start-Sleep -Seconds 300", "timeout_secs": 1}),
        )
        .await,
    );
    assert!(started.elapsed() < Duration::from_secs(20));
    assert!(msg.contains("timed out after 1s"), "{msg}");
}
