//! Layer 2: Harbor / Terminal-Bench runner and ATIF + proxy telemetry loader.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::manifest::TargetSpec;
use crate::proxy::ProxyRecord;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarborConfig {
    /// Local task directory (e.g. `bench/tasks/smoke`) or Harbor registry dataset name (e.g. `terminal-bench@2.0`).
    pub dataset: String,
    pub model: String,
    pub trials: u32,
    pub concurrency: u32,
    /// Directory containing `pyproject.toml` and `mot_bench_agents/` (default: `bench/harbor`).
    pub harbor_project_dir: PathBuf,
    /// Optional proxy URL reachable from inside containers (e.g. `http://host.docker.internal:18080`).
    pub proxy_base_url: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureMode {
    Passed,
    TestFail,
    Timeout,
    AgentError,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialRecord {
    pub target: String,
    pub task_id: String,
    pub trial_idx: u32,
    pub reward: f64,
    pub passed: bool,
    pub failure_mode: FailureMode,
    pub wall_time_sec: Option<f64>,
    pub turns: u32,
    pub tool_calls: u32,
    pub tool_errors: u32,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_creation_tokens: u64,
    pub turn1_prompt_tokens: Option<u64>,
    pub estimated_usd: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QualityReport {
    pub dataset: String,
    pub trials: Vec<TrialRecord>,
}

impl QualityReport {
    pub fn save(&self, dir: &Path) -> Result<()> {
        let path = dir.join("quality.json");
        std::fs::write(&path, serde_json::to_string_pretty(self)?)
            .with_context(|| format!("cannot write {}", path.display()))?;
        Ok(())
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("quality.json");
        let data = std::fs::read_to_string(&path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        Ok(serde_json::from_str(&data)?)
    }
}

/// Run Harbor for each target and aggregate results + ATIF trajectories + proxy logs.
pub fn run_harbor_suite(
    targets: &[TargetSpec],
    cfg: &HarborConfig,
    run_dir: &Path,
    proxy_log: Option<&Path>,
) -> Result<QualityReport> {
    let jobs_root = run_dir.join("harbor_jobs");
    std::fs::create_dir_all(&jobs_root)?;

    let mut all_trials = Vec::new();
    for target in targets {
        let Some(import_path) = target.kind.harbor_agent_import() else {
            bail!(
                "target `{}` has no built-in Harbor adapter (supported: mot, claude, pi, omp, agy)",
                target.name
            );
        };
        let target_jobs = jobs_root.join(&target.name);
        std::fs::create_dir_all(&target_jobs)?;

        let mut cmd = Command::new("uv");
        cmd.arg("run")
            .arg("--project")
            .arg(&cfg.harbor_project_dir)
            .arg("harbor")
            .arg("run");

        if Path::new(&cfg.dataset).exists() {
            cmd.arg("--path").arg(&cfg.dataset);
        } else {
            cmd.arg("--dataset").arg(&cfg.dataset);
        }

        let model_arg = if cfg.model.contains('/') {
            cfg.model.clone()
        } else {
            format!("anthropic/{}", cfg.model)
        };

        cmd.arg("--agent-import-path")
            .arg(import_path)
            .arg("--model")
            .arg(&model_arg)
            .arg("--n-attempts")
            .arg(cfg.trials.to_string())
            .arg("--n-concurrent")
            .arg(cfg.concurrency.to_string())
            .arg("--jobs-dir")
            .arg(&target_jobs);

        // Pass host binary path (for `mot` local binary builds) and proxy URL to the adapter.
        cmd.env("MOT_BENCH_TARGET_NAME", &target.name)
            .env("MOT_BENCH_TARGET_BIN", &target.binary)
            .env("MOT_BENCH_MODEL", &cfg.model);
        if let Some(ref proxy_url) = cfg.proxy_base_url {
            cmd.env(
                "MOT_BENCH_PROXY_URL",
                format!(
                    "{}/t/{}/harbor",
                    proxy_url.trim_end_matches('/'),
                    target.name
                ),
            );
        }

        let status = cmd.status().with_context(|| {
            format!(
                "failed to invoke `uv run harbor` for target `{}`",
                target.name
            )
        })?;
        if !status.success() {
            bail!(
                "harbor run failed for target `{}` with exit status {}",
                target.name,
                status
            );
        }

        let parsed = parse_harbor_jobs_dir(&target.name, &target_jobs)?;
        all_trials.extend(parsed);
    }

    if let Some(log_path) = proxy_log
        && log_path.exists()
    {
        attach_proxy_telemetry(&mut all_trials, log_path)?;
    }

    Ok(QualityReport {
        dataset: cfg.dataset.clone(),
        trials: all_trials,
    })
}

/// Walk a Harbor jobs directory and extract per-trial rewards, wall times, and ATIF stats.
pub fn parse_harbor_jobs_dir(target: &str, jobs_dir: &Path) -> Result<Vec<TrialRecord>> {
    let mut records = Vec::new();
    let mut trial_dirs = Vec::new();
    collect_trial_dirs(jobs_dir, &mut trial_dirs)?;
    trial_dirs.sort();

    let mut per_task_idx: BTreeMap<String, u32> = BTreeMap::new();
    for dir in trial_dirs {
        let task_id = infer_task_id(&dir);
        let idx = per_task_idx.entry(task_id.clone()).or_insert(0);
        let trial_idx = *idx;
        *idx += 1;

        let (reward, failure_mode, wall_time_sec) = read_trial_outcome(&dir);
        let atif = read_atif_summary(&dir.join("agent/trajectory.json"));

        records.push(TrialRecord {
            target: target.to_string(),
            task_id,
            trial_idx,
            reward,
            passed: reward >= 1.0 - 1e-9,
            failure_mode,
            wall_time_sec,
            turns: atif.turns,
            tool_calls: atif.tool_calls,
            tool_errors: atif.tool_errors,
            input_tokens: atif.input_tokens,
            output_tokens: atif.output_tokens,
            cache_read_tokens: atif.cache_read_tokens,
            cache_creation_tokens: atif.cache_creation_tokens,
            turn1_prompt_tokens: atif.turn1_prompt_tokens,
            estimated_usd: atif.estimated_usd,
        });
    }
    Ok(records)
}

fn collect_trial_dirs(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    let has_verifier = dir.join("verifier").is_dir();
    let has_result = dir.join("result.json").is_file();
    if has_verifier || (has_result && dir.join("agent").is_dir()) {
        out.push(dir.to_path_buf());
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            collect_trial_dirs(&entry.path(), out)?;
        }
    }
    Ok(())
}

fn infer_task_id(trial_dir: &Path) -> String {
    if let Ok(data) = std::fs::read_to_string(trial_dir.join("result.json"))
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&data)
        && let Some(name) = v.get("task_name").and_then(|s| s.as_str())
    {
        return name.to_string();
    }
    trial_dir
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.split("__").next().unwrap_or(s).to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn read_trial_outcome(trial_dir: &Path) -> (f64, FailureMode, Option<f64>) {
    let mut reward = 0.0;
    let mut wall_time_sec = None;
    let mut exception_type: Option<String> = None;

    if let Ok(data) = std::fs::read_to_string(trial_dir.join("result.json"))
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&data)
    {
        if let Some(r) = v
            .pointer("/verifier_result/rewards/reward")
            .and_then(|x| x.as_f64())
        {
            reward = r;
        }
        if let Some(sec) = v.get("duration_sec").and_then(|x| x.as_f64()) {
            wall_time_sec = Some(sec);
        }
        if let Some(exc) = v
            .pointer("/exception_info/exception_type")
            .and_then(|x| x.as_str())
        {
            exception_type = Some(exc.to_string());
        }
    }

    // Fallback to Harbor's standard verifier/reward.txt or reward.json.
    if reward == 0.0 {
        if let Ok(txt) = std::fs::read_to_string(trial_dir.join("verifier/reward.txt"))
            && let Ok(val) = txt.trim().parse::<f64>()
        {
            reward = val;
        } else if let Ok(txt) = std::fs::read_to_string(trial_dir.join("verifier/reward.json"))
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt)
            && let Some(val) = v.get("reward").and_then(|x| x.as_f64())
        {
            reward = val;
        }
    }

    let failure_mode = if reward >= 1.0 - 1e-9 {
        FailureMode::Passed
    } else if let Some(ref exc) = exception_type {
        if exc.to_ascii_lowercase().contains("timeout") {
            FailureMode::Timeout
        } else {
            FailureMode::AgentError
        }
    } else {
        FailureMode::TestFail
    };

    (reward, failure_mode, wall_time_sec)
}

#[derive(Default)]
struct AtifSummary {
    turns: u32,
    tool_calls: u32,
    tool_errors: u32,
    input_tokens: u64,
    output_tokens: u64,
    cache_read_tokens: u64,
    cache_creation_tokens: u64,
    turn1_prompt_tokens: Option<u64>,
    estimated_usd: f64,
}

fn read_atif_summary(path: &Path) -> AtifSummary {
    let Ok(data) = std::fs::read_to_string(path) else {
        return AtifSummary::default();
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&data) else {
        return AtifSummary::default();
    };
    let mut s = AtifSummary::default();
    if let Some(steps) = v.get("steps").and_then(|x| x.as_array()) {
        for step in steps {
            if step.get("source").and_then(|x| x.as_str()) == Some("agent") {
                s.turns += 1;
            }
            if let Some(calls) = step.get("tool_calls").and_then(|x| x.as_array()) {
                s.tool_calls += calls.len() as u32;
            }
            if let Some(results) = step
                .pointer("/observation/results")
                .and_then(|x| x.as_array())
            {
                for r in results {
                    if r.get("is_error").and_then(|x| x.as_bool()).unwrap_or(false) {
                        s.tool_errors += 1;
                    }
                }
            }
            if let Some(m) = step.get("metrics") {
                let p = m.get("prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
                let c = m
                    .get("completion_tokens")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(0);
                let cr = m.get("cached_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
                let cw = m
                    .get("cache_creation_tokens")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(0);
                if s.turn1_prompt_tokens.is_none() && (p > 0 || cr > 0 || cw > 0) {
                    s.turn1_prompt_tokens = Some(p + cr + cw);
                }
                s.input_tokens += p;
                s.output_tokens += c;
                s.cache_read_tokens += cr;
                s.cache_creation_tokens += cw;
                if let Some(usd) = m.get("cost_usd").and_then(|x| x.as_f64()) {
                    s.estimated_usd += usd;
                }
            }
        }
    }
    s
}

/// Enrich trial records with exact proxy telemetry when ATIF lacks token/cost data.
fn attach_proxy_telemetry(trials: &mut [TrialRecord], proxy_log: &Path) -> Result<()> {
    let data = std::fs::read_to_string(proxy_log)?;
    let mut by_target: BTreeMap<String, Vec<ProxyRecord>> = BTreeMap::new();
    for line in data.lines() {
        if let Ok(rec) = serde_json::from_str::<ProxyRecord>(line)
            && let Some(ref target) = rec.target
        {
            by_target.entry(target.clone()).or_default().push(rec);
        }
    }
    // If ATIF didn't supply token/cost numbers for a target, distribute proxy totals across its trials.
    for (target, recs) in by_target {
        let target_trials: Vec<&mut TrialRecord> =
            trials.iter_mut().filter(|t| t.target == target).collect();
        let n = target_trials.len();
        if n == 0
            || target_trials
                .iter()
                .any(|t| t.input_tokens > 0 || t.estimated_usd > 0.0)
        {
            continue;
        }
        let total_in: u64 = recs.iter().map(|r| r.input_tokens).sum();
        let total_out: u64 = recs.iter().map(|r| r.output_tokens).sum();
        let total_cr: u64 = recs.iter().map(|r| r.cache_read_tokens).sum();
        let total_cw: u64 = recs.iter().map(|r| r.cache_creation_tokens).sum();
        let total_usd: f64 = recs.iter().map(|r| r.estimated_usd).sum();
        let first_prompt = recs
            .first()
            .map(|r| r.input_tokens + r.cache_read_tokens + r.cache_creation_tokens);
        for t in target_trials {
            t.input_tokens = total_in / n as u64;
            t.output_tokens = total_out / n as u64;
            t.cache_read_tokens = total_cr / n as u64;
            t.cache_creation_tokens = total_cw / n as u64;
            t.estimated_usd = total_usd / n as f64;
            t.turn1_prompt_tokens = t.turn1_prompt_tokens.or(first_prompt);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn parses_harbor_trial_and_atif_trajectory() {
        let tmp = TempDir::new().unwrap();
        let trial_dir = tmp.path().join("job1/fix-bug__abc123");
        std::fs::create_dir_all(trial_dir.join("verifier")).unwrap();
        std::fs::create_dir_all(trial_dir.join("agent")).unwrap();
        std::fs::write(trial_dir.join("verifier/reward.txt"), "1.0\n").unwrap();
        std::fs::write(
            trial_dir.join("result.json"),
            r#"{"task_name":"fix-bug","duration_sec":12.5}"#,
        )
        .unwrap();
        std::fs::write(
            trial_dir.join("agent/trajectory.json"),
            r#"{
                "schema_version": "ATIF-v1.2",
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "tool_calls": [{"function_name": "read"}],
                        "observation": {"results": [{"is_error": false}]},
                        "metrics": {"prompt_tokens": 500, "completion_tokens": 100, "cached_tokens": 200, "cost_usd": 0.003}
                    }
                ]
            }"#,
        )
        .unwrap();

        let recs = parse_harbor_jobs_dir("mot", tmp.path()).unwrap();
        assert_eq!(recs.len(), 1);
        let r = &recs[0];
        assert_eq!(r.task_id, "fix-bug");
        assert!(r.passed);
        assert_eq!(r.turns, 1);
        assert_eq!(r.tool_calls, 1);
        assert_eq!(r.tool_errors, 0);
        assert_eq!(r.turn1_prompt_tokens, Some(700));
        assert!((r.wall_time_sec.unwrap() - 12.5).abs() < 1e-6);
    }
}
