//! `mot-bench`: standards-based performance & quality benchmarking CLI for `mot`
//! and competing AI coding-agent harnesses.

mod harbor;
mod manifest;
mod perf;
mod proxy;
mod report;
mod stats;

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use serde::Deserialize;

use crate::harbor::{HarborConfig, QualityReport, run_harbor_suite};
use crate::manifest::{RunManifest, TargetSpec};
use crate::perf::{PerfConfig, PerfReport, run_perf};
use crate::proxy::{DEFAULT_UPSTREAM, RecordingProxy};
use crate::report::{render_compare_markdown, render_run_markdown, summarize_run};

#[derive(Parser)]
#[command(
    name = "mot-bench",
    version,
    about = "Benchmark mot and competing AI agent harnesses"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run Layer 1 local performance micro-benchmarks (boot, TUI first-paint, TTFT, RSS)
    Perf {
        /// Target harness spec: `NAME=BINARY` or `BINARY` (repeatable)
        #[arg(long = "target", required = true)]
        targets: Vec<String>,
        /// Pinned Anthropic model ID
        #[arg(long, default_value = "claude-sonnet-4-5-20250929")]
        model: String,
        #[arg(long, default_value_t = 3)]
        warmup: u32,
        #[arg(long, default_value_t = 30)]
        boot_runs: u32,
        #[arg(long, default_value_t = 15)]
        ttft_runs: u32,
        #[arg(long, default_value_t = 10)]
        tui_runs: u32,
        /// Skip deterministic mock-API TTFT benchmark
        #[arg(long)]
        no_mock_ttft: bool,
        /// Also run interleaved live-API TTFT (requires ANTHROPIC_API_KEY)
        #[arg(long)]
        live_ttft: bool,
        /// Skip interactive PTY TUI first-paint benchmark
        #[arg(long)]
        no_tui: bool,
        /// Output directory for run artifacts [default: bench/results/<timestamp>]
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run the standalone transparent Anthropic recording proxy
    Proxy {
        #[arg(long, default_value = "127.0.0.1:18080")]
        bind: String,
        #[arg(long, default_value = DEFAULT_UPSTREAM)]
        upstream: String,
        #[arg(long)]
        log: PathBuf,
    },
    /// Run a full hybrid benchmark (Layer 1 perf + Layer 2 Harbor quality) from a profile or flags
    Run {
        /// Path to a TOML benchmark profile (e.g. bench/profiles/smoke.toml)
        #[arg(long)]
        profile: Option<PathBuf>,
        /// Target harness spec: `NAME=BINARY` or `BINARY` (overrides profile targets)
        #[arg(long = "target")]
        targets: Vec<String>,
        /// Harbor dataset name or local task directory (overrides profile)
        #[arg(long)]
        dataset: Option<String>,
        /// Pinned Anthropic model ID (overrides profile)
        #[arg(long)]
        model: Option<String>,
        /// Trials per task (overrides profile)
        #[arg(long)]
        trials: Option<u32>,
        /// Concurrent Harbor containers (overrides profile)
        #[arg(long)]
        concurrency: Option<u32>,
        #[arg(long)]
        skip_perf: bool,
        #[arg(long)]
        skip_quality: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Compare two benchmark runs (or two targets within the same run) with statistical tests
    Compare {
        run_a: PathBuf,
        run_b: PathBuf,
        /// Target name inside run_a (defaults to first target)
        #[arg(long)]
        target_a: Option<String>,
        /// Target name inside run_b (defaults to first target)
        #[arg(long)]
        target_b: Option<String>,
    },
    /// Re-render the standard per-category Markdown report for an existing run directory
    Report { run_dir: PathBuf },
}

#[derive(Debug, Default, Deserialize)]
struct ProfileFile {
    dataset: Option<String>,
    model: Option<String>,
    trials: Option<u32>,
    concurrency: Option<u32>,
    harbor_project_dir: Option<PathBuf>,
    #[serde(default)]
    targets: Vec<TargetSpec>,
    #[serde(default)]
    perf: ProfilePerf,
}

#[derive(Debug, Default, Deserialize)]
struct ProfilePerf {
    warmup: Option<u32>,
    boot_runs: Option<u32>,
    ttft_runs: Option<u32>,
    tui_runs: Option<u32>,
    mock_ttft: Option<bool>,
    live_ttft: Option<bool>,
    tui_paint: Option<bool>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Perf {
            targets,
            model,
            warmup,
            boot_runs,
            ttft_runs,
            tui_runs,
            no_mock_ttft,
            live_ttft,
            no_tui,
            out,
        } => {
            let specs = parse_targets(&targets)?;
            let run_id = default_run_id("perf");
            let run_dir = out.unwrap_or_else(|| PathBuf::from("bench/results").join(&run_id));
            let repo_dir = std::env::current_dir()?;
            let manifest =
                RunManifest::new(run_id, Some(model.clone()), None, 0, &specs, &repo_dir);
            manifest.save(&run_dir)?;

            let cfg = PerfConfig {
                warmup,
                boot_runs,
                ttft_runs,
                tui_runs,
                run_mock_ttft: !no_mock_ttft,
                run_live_ttft: live_ttft,
                run_tui_paint: !no_tui,
                model,
                timeout: Duration::from_secs(15),
            };
            let perf_report = run_perf(&specs, &cfg).await?;
            perf_report.save(&run_dir)?;

            let summaries = summarize_run(&manifest, Some(&perf_report), None);
            let md = render_run_markdown(&manifest, &summaries);
            std::fs::write(run_dir.join("report.md"), &md)?;
            std::fs::write(
                run_dir.join("summary.json"),
                serde_json::to_string_pretty(&summaries)?,
            )?;
            println!("{md}");
            eprintln!("Saved run artifacts to {}", run_dir.display());
            Ok(())
        }
        Command::Proxy {
            bind,
            upstream,
            log,
        } => {
            let proxy = RecordingProxy::start(&bind, upstream, log.clone()).await?;
            eprintln!(
                "Recording proxy listening on {} (logging to {}). Press Ctrl-C to stop.",
                proxy.listen_addr,
                log.display()
            );
            tokio::signal::ctrl_c().await?;
            proxy.stop();
            Ok(())
        }
        Command::Run {
            profile,
            targets,
            dataset,
            model,
            trials,
            concurrency,
            skip_perf,
            skip_quality,
            out,
        } => {
            let prof = match profile {
                Some(ref p) => {
                    let text = std::fs::read_to_string(p)
                        .with_context(|| format!("cannot read profile {}", p.display()))?;
                    toml::from_str::<ProfileFile>(&text)
                        .with_context(|| format!("invalid profile {}", p.display()))?
                }
                None => ProfileFile::default(),
            };

            let specs = if !targets.is_empty() {
                parse_targets(&targets)?
            } else if !prof.targets.is_empty() {
                prof.targets
            } else {
                bail!(
                    "no targets provided (pass --target NAME=BINARY or specify targets in profile)"
                );
            };

            let model = model
                .or(prof.model)
                .unwrap_or_else(|| "claude-sonnet-4-5-20250929".to_string());
            let dataset = dataset
                .or(prof.dataset)
                .unwrap_or_else(|| "bench/tasks/smoke".to_string());
            let trials = trials.or(prof.trials).unwrap_or(3);
            let concurrency = concurrency.or(prof.concurrency).unwrap_or(4);
            let harbor_project_dir = prof
                .harbor_project_dir
                .unwrap_or_else(|| PathBuf::from("bench/harbor"));

            let run_id = default_run_id("run");
            let run_dir = out.unwrap_or_else(|| PathBuf::from("bench/results").join(&run_id));
            let repo_dir = std::env::current_dir()?;
            let manifest = RunManifest::new(
                run_id,
                Some(model.clone()),
                if skip_quality {
                    None
                } else {
                    Some(dataset.clone())
                },
                if skip_quality { 0 } else { trials },
                &specs,
                &repo_dir,
            );
            manifest.save(&run_dir)?;

            let perf_report = if !skip_perf {
                let mut pcfg = PerfConfig {
                    model: model.clone(),
                    ..Default::default()
                };
                if let Some(v) = prof.perf.warmup {
                    pcfg.warmup = v;
                }
                if let Some(v) = prof.perf.boot_runs {
                    pcfg.boot_runs = v;
                }
                if let Some(v) = prof.perf.ttft_runs {
                    pcfg.ttft_runs = v;
                }
                if let Some(v) = prof.perf.tui_runs {
                    pcfg.tui_runs = v;
                }
                if let Some(v) = prof.perf.mock_ttft {
                    pcfg.run_mock_ttft = v;
                }
                if let Some(v) = prof.perf.live_ttft {
                    pcfg.run_live_ttft = v;
                }
                if let Some(v) = prof.perf.tui_paint {
                    pcfg.run_tui_paint = v;
                }
                let r = run_perf(&specs, &pcfg).await?;
                r.save(&run_dir)?;
                Some(r)
            } else {
                None
            };

            let quality_report = if !skip_quality {
                let proxy_log = run_dir.join("proxy.jsonl");
                // Prefer a low non-ephemeral port (18081..18100) before falling back to `:0`
                // so WSL2 localhostForwarding avoids Windows Hyper-V excluded ephemeral ranges.
                let mut proxy = None;
                for port in 18081u16..18100 {
                    if let Ok(p) = RecordingProxy::start(
                        &format!("0.0.0.0:{port}"),
                        DEFAULT_UPSTREAM.to_string(),
                        proxy_log.clone(),
                    )
                    .await
                    {
                        proxy = Some(p);
                        break;
                    }
                }
                let proxy = match proxy {
                    Some(p) => p,
                    None => {
                        RecordingProxy::start(
                            "0.0.0.0:0",
                            DEFAULT_UPSTREAM.to_string(),
                            proxy_log.clone(),
                        )
                        .await?
                    }
                };
                let port = proxy
                    .listen_addr
                    .rsplit(':')
                    .next()
                    .unwrap_or("18080")
                    .to_string();
                let container_proxy_url = format!("http://host.docker.internal:{port}");
                let hcfg = HarborConfig {
                    dataset,
                    model,
                    trials,
                    concurrency,
                    harbor_project_dir,
                    proxy_base_url: Some(container_proxy_url),
                };
                let qr = run_harbor_suite(&specs, &hcfg, &run_dir, Some(&proxy_log));
                proxy.stop();
                let qr = qr?;
                qr.save(&run_dir)?;
                Some(qr)
            } else {
                None
            };

            let summaries = summarize_run(&manifest, perf_report.as_ref(), quality_report.as_ref());
            let md = render_run_markdown(&manifest, &summaries);
            std::fs::write(run_dir.join("report.md"), &md)?;
            std::fs::write(
                run_dir.join("summary.json"),
                serde_json::to_string_pretty(&summaries)?,
            )?;
            println!("{md}");
            eprintln!("Saved run artifacts to {}", run_dir.display());
            Ok(())
        }
        Command::Compare {
            run_a,
            run_b,
            target_a,
            target_b,
        } => {
            let (label_a, perf_a, trials_a) = load_target_data(&run_a, target_a.as_deref())?;
            let (label_b, perf_b, trials_b) = load_target_data(&run_b, target_b.as_deref())?;
            let md = render_compare_markdown(
                &label_a,
                &label_b,
                perf_a.as_ref(),
                perf_b.as_ref(),
                &trials_a,
                &trials_b,
            );
            println!("{md}");
            Ok(())
        }
        Command::Report { run_dir } => {
            let manifest = RunManifest::load(&run_dir)?;
            let perf = PerfReport::load(&run_dir).ok();
            let quality = QualityReport::load(&run_dir).ok();
            let summaries = summarize_run(&manifest, perf.as_ref(), quality.as_ref());
            let md = render_run_markdown(&manifest, &summaries);
            println!("{md}");
            Ok(())
        }
    }
}

fn parse_targets(raw: &[String]) -> Result<Vec<TargetSpec>> {
    raw.iter().map(|s| TargetSpec::parse(s)).collect()
}

fn default_run_id(prefix: &str) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{prefix}_{secs}")
}

fn load_target_data(
    run_dir: &Path,
    target_opt: Option<&str>,
) -> Result<(
    String,
    Option<perf::TargetPerfResult>,
    Vec<harbor::TrialRecord>,
)> {
    let manifest = RunManifest::load(run_dir)?;
    let perf = PerfReport::load(run_dir).ok();
    let quality = QualityReport::load(run_dir).ok();

    let target_name = match target_opt {
        Some(t) => t.to_string(),
        None => manifest
            .targets
            .first()
            .map(|t| t.name.clone())
            .with_context(|| format!("no targets in {}", run_dir.display()))?,
    };
    let perf_res = perf.and_then(|p| p.results.into_iter().find(|r| r.target == target_name));
    let trials = quality
        .map(|q| {
            q.trials
                .into_iter()
                .filter(|t| t.target == target_name)
                .collect()
        })
        .unwrap_or_default();
    let label = format!("{}:{}", manifest.run_id, target_name);
    Ok((label, perf_res, trials))
}
