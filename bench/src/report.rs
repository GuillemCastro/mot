//! Standard per-category Markdown & JSON reporting and A/B comparisons.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::harbor::{FailureMode, QualityReport, TrialRecord};
use crate::manifest::RunManifest;
use crate::perf::{PerfReport, TargetPerfResult};
use crate::stats::{
    DiffVerdict, MetricDiff, SummaryStats, classify_diff, compare_unpaired, mcnemar_p_value,
    paired_bootstrap_ci_95, pareto_frontier, unbiased_pass_at_k, unbiased_pass_pow_k,
    wilcoxon_signed_rank_p_value, wilson_ci_95,
};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TargetSummary {
    pub target: String,
    // Quality
    pub tasks: usize,
    pub total_trials: usize,
    pub k: usize,
    pub pass_at_1: Option<f64>,
    pub pass_at_1_ci95: Option<(f64, f64)>,
    pub pass_at_k: Option<f64>,
    pub pass_pow_k: Option<f64>,
    pub failure_counts: BTreeMap<String, usize>,
    // Speed
    pub boot_ms: Option<SummaryStats>,
    pub tui_first_paint_ms: Option<SummaryStats>,
    pub ttft_mock_ms: Option<SummaryStats>,
    pub ttft_live_ms: Option<SummaryStats>,
    pub task_wall_sec: Option<SummaryStats>,
    // Efficiency
    pub usd_per_task: Option<f64>,
    pub usd_per_solved: Option<f64>,
    pub turn1_prompt_tokens: Option<SummaryStats>,
    pub cache_hit_rate: Option<f64>,
    pub turns_per_task: Option<SummaryStats>,
    pub tool_error_rate: Option<f64>,
    // Footprint
    pub boot_rss_mb: Option<f64>,
    pub run_rss_mb: Option<f64>,
    pub binary_size_mb: Option<f64>,
    // Notes / skipped or failed checks
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    // Pareto frontier membership
    pub pareto_quality_cost: bool,
    pub pareto_quality_time: bool,
}

pub fn summarize_run(
    manifest: &RunManifest,
    perf: Option<&PerfReport>,
    quality: Option<&QualityReport>,
) -> Vec<TargetSummary> {
    let mut names: Vec<String> = manifest.targets.iter().map(|t| t.name.clone()).collect();
    if let Some(p) = perf {
        for r in &p.results {
            if !names.contains(&r.target) {
                names.push(r.target.clone());
            }
        }
    }
    if let Some(q) = quality {
        for t in &q.trials {
            if !names.contains(&t.target) {
                names.push(t.target.clone());
            }
        }
    }

    let mut summaries: Vec<TargetSummary> = names
        .into_iter()
        .map(|name| {
            let p_res = perf.and_then(|p| p.results.iter().find(|r| r.target == name));
            let q_trials: Vec<&TrialRecord> = quality
                .map(|q| q.trials.iter().filter(|t| t.target == name).collect())
                .unwrap_or_default();
            build_target_summary(&name, p_res, &q_trials)
        })
        .collect();

    // Compute standard 2D Pareto frontiers (Quality vs. Cost $/solved, Quality vs. Wall Time).
    let qc_points: Vec<(String, f64, f64)> = summaries
        .iter()
        .filter_map(|s| Some((s.target.clone(), s.pass_at_1?, s.usd_per_solved?)))
        .collect();
    let qc_front = pareto_frontier(&qc_points);

    let qt_points: Vec<(String, f64, f64)> = summaries
        .iter()
        .filter_map(|s| {
            Some((
                s.target.clone(),
                s.pass_at_1?,
                s.task_wall_sec.as_ref()?.median,
            ))
        })
        .collect();
    let qt_front = pareto_frontier(&qt_points);

    for s in &mut summaries {
        s.pareto_quality_cost = qc_front.contains(&s.target);
        s.pareto_quality_time = qt_front.contains(&s.target);
    }
    summaries
}

fn build_target_summary(
    name: &str,
    perf: Option<&TargetPerfResult>,
    trials: &[&TrialRecord],
) -> TargetSummary {
    let mut s = TargetSummary {
        target: name.to_string(),
        ..Default::default()
    };

    if let Some(p) = perf {
        s.boot_ms = SummaryStats::from_samples(&p.boot_ms);
        s.tui_first_paint_ms = SummaryStats::from_samples(&p.tui_first_paint_ms);
        s.ttft_mock_ms = SummaryStats::from_samples(&p.ttft_mock_ms);
        s.ttft_live_ms = SummaryStats::from_samples(&p.ttft_live_ms);
        s.binary_size_mb = p.binary_size_bytes.map(|b| b as f64 / (1024.0 * 1024.0));
        s.boot_rss_mb = p
            .boot_rss_kb
            .iter()
            .copied()
            .max()
            .map(|kb| kb as f64 / 1024.0);
        s.run_rss_mb = p
            .ttft_mock_rss_kb
            .iter()
            .copied()
            .max()
            .map(|kb| kb as f64 / 1024.0);
        s.notes = p.notes.clone();
    }

    if !trials.is_empty() {
        let mut by_task: BTreeMap<&str, Vec<&TrialRecord>> = BTreeMap::new();
        for t in trials {
            by_task.entry(t.task_id.as_str()).or_default().push(*t);
        }
        s.tasks = by_task.len();
        s.total_trials = trials.len();
        let min_k = by_task.values().map(|v| v.len()).min().unwrap_or(1);
        s.k = min_k;

        let passed_trials = trials.iter().filter(|t| t.passed).count();
        let p1 = passed_trials as f64 / trials.len() as f64;
        s.pass_at_1 = Some(p1);
        s.pass_at_1_ci95 = Some(wilson_ci_95(passed_trials as f64, trials.len() as f64));

        let pass_k_mean = by_task
            .values()
            .map(|v| {
                let c = v.iter().filter(|t| t.passed).count();
                unbiased_pass_at_k(v.len(), c, min_k)
            })
            .sum::<f64>()
            / by_task.len() as f64;
        let pass_pow_mean = by_task
            .values()
            .map(|v| {
                let c = v.iter().filter(|t| t.passed).count();
                unbiased_pass_pow_k(v.len(), c, min_k)
            })
            .sum::<f64>()
            / by_task.len() as f64;
        s.pass_at_k = Some(pass_k_mean);
        s.pass_pow_k = Some(pass_pow_mean);

        for t in trials {
            let label = match t.failure_mode {
                FailureMode::Passed => "passed",
                FailureMode::TestFail => "test_fail",
                FailureMode::Timeout => "timeout",
                FailureMode::AgentError => "agent_error",
                FailureMode::Unknown => "unknown",
            };
            *s.failure_counts.entry(label.to_string()).or_insert(0) += 1;
        }

        let wall_times: Vec<f64> = trials.iter().filter_map(|t| t.wall_time_sec).collect();
        s.task_wall_sec = SummaryStats::from_samples(&wall_times);

        let total_usd: f64 = trials.iter().map(|t| t.estimated_usd).sum();
        if total_usd > 0.0 {
            s.usd_per_task = Some(total_usd / trials.len() as f64);
            if passed_trials > 0 {
                s.usd_per_solved = Some(total_usd / passed_trials as f64);
            }
        }

        let turn1: Vec<f64> = trials
            .iter()
            .filter_map(|t| t.turn1_prompt_tokens.map(|x| x as f64))
            .collect();
        s.turn1_prompt_tokens = SummaryStats::from_samples(&turn1);

        let total_in: u64 = trials.iter().map(|t| t.input_tokens).sum();
        let total_cr: u64 = trials.iter().map(|t| t.cache_read_tokens).sum();
        let total_cw: u64 = trials.iter().map(|t| t.cache_creation_tokens).sum();
        let denom = total_in + total_cr + total_cw;
        if denom > 0 {
            s.cache_hit_rate = Some(total_cr as f64 / denom as f64);
        }

        let turns: Vec<f64> = trials
            .iter()
            .filter(|t| t.turns > 0)
            .map(|t| t.turns as f64)
            .collect();
        s.turns_per_task = SummaryStats::from_samples(&turns);

        let total_calls: u32 = trials.iter().map(|t| t.tool_calls).sum();
        let total_errs: u32 = trials.iter().map(|t| t.tool_errors).sum();
        if total_calls > 0 {
            s.tool_error_rate = Some(total_errs as f64 / total_calls as f64);
        }
    }

    s
}

/// Render a clean Markdown report grouped strictly by standard category.
pub fn render_run_markdown(manifest: &RunManifest, summaries: &[TargetSummary]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# mot-bench Report — `{}`\n", manifest.run_id);
    if let Some(ref m) = manifest.model {
        let _ = writeln!(out, "- **Model**: `{m}`");
    }
    if let Some(ref d) = manifest.dataset {
        let _ = writeln!(
            out,
            "- **Dataset**: `{d}` (trials: `k = {}`)",
            manifest.trials
        );
    }
    if let Some(ref g) = manifest.git {
        let dirty = if g.dirty { " (dirty)" } else { "" };
        let _ = writeln!(
            out,
            "- **Repo Git**: `{}`{dirty}",
            &g.sha[..g.sha.len().min(10)]
        );
    }
    let _ = writeln!(
        out,
        "- **Host**: `{} / {}` ({} CPUs)\n",
        manifest.host.os, manifest.host.arch, manifest.host.cpu_count
    );

    // 1. Quality
    if summaries.iter().any(|s| s.pass_at_1.is_some()) {
        let _ = writeln!(out, "## Quality\n");
        let _ = writeln!(
            out,
            "| Harness | Tasks | pass@1 (95% CI) | pass@k | pass^k | Pareto (Q/Cost) | Pareto (Q/Time) |"
        );
        let _ = writeln!(out, "|---|---:|---:|---:|---:|:---:|:---:|");
        for s in summaries {
            let p1 = match (s.pass_at_1, s.pass_at_1_ci95) {
                (Some(p), Some((lo, hi))) => {
                    format!("{:.1}% [{:.1}–{:.1}%]", p * 100.0, lo * 100.0, hi * 100.0)
                }
                _ => "—".into(),
            };
            let pk = s
                .pass_at_k
                .map(|v| format!("{:.1}%", v * 100.0))
                .unwrap_or_else(|| "—".into());
            let ppk = s
                .pass_pow_k
                .map(|v| format!("{:.1}%", v * 100.0))
                .unwrap_or_else(|| "—".into());
            let pc = if s.pareto_quality_cost { "★" } else { "" };
            let pt = if s.pareto_quality_time { "★" } else { "" };
            let _ = writeln!(
                out,
                "| {} | {} (k={}) | {} | {} | {} | {} | {} |",
                s.target, s.tasks, s.k, p1, pk, ppk, pc, pt
            );
        }
        let _ = writeln!(out);
    }

    // 2. Speed
    let _ = writeln!(out, "## Speed\n");
    let _ = writeln!(
        out,
        "| Harness | CLI Boot (p50 / p95) | TUI First-Paint (p50 / p95) | TTFT Overhead Mock (p50 / p95) | TTFT Live (p50) | Task Wall Time (p50 / p90) |"
    );
    let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|");
    for s in summaries {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} |",
            s.target,
            fmt_ms_pair(&s.boot_ms),
            fmt_ms_pair(&s.tui_first_paint_ms),
            fmt_ms_pair(&s.ttft_mock_ms),
            s.ttft_live_ms
                .as_ref()
                .map(|x| format!("{:.1} ms", x.median))
                .unwrap_or_else(|| "—".into()),
            fmt_sec_p50_p90(&s.task_wall_sec),
        );
    }
    let _ = writeln!(out);

    // 3. Efficiency
    if summaries
        .iter()
        .any(|s| s.usd_per_task.is_some() || s.turns_per_task.is_some())
    {
        let _ = writeln!(out, "## Efficiency\n");
        let _ = writeln!(
            out,
            "| Harness | $/task | $/solved | Turn-1 Prompt Tokens (p50) | Cache Hit % | Turns/Task (p50) | Tool Error % |"
        );
        let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|");
        for s in summaries {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} | {} | {} |",
                s.target,
                s.usd_per_task
                    .map(|v| format!("${v:.4}"))
                    .unwrap_or_else(|| "—".into()),
                s.usd_per_solved
                    .map(|v| format!("${v:.4}"))
                    .unwrap_or_else(|| "—".into()),
                s.turn1_prompt_tokens
                    .as_ref()
                    .map(|v| format!("{:.0}", v.median))
                    .unwrap_or_else(|| "—".into()),
                s.cache_hit_rate
                    .map(|v| format!("{:.1}%", v * 100.0))
                    .unwrap_or_else(|| "—".into()),
                s.turns_per_task
                    .as_ref()
                    .map(|v| format!("{:.1}", v.median))
                    .unwrap_or_else(|| "—".into()),
                s.tool_error_rate
                    .map(|v| format!("{:.1}%", v * 100.0))
                    .unwrap_or_else(|| "—".into()),
            );
        }
        let _ = writeln!(out);
    }

    // 4. Footprint
    let _ = writeln!(out, "## Footprint\n");
    let _ = writeln!(
        out,
        "| Harness | Boot RSS (MB) | Run RSS (MB) | Binary Size (MB) |"
    );
    let _ = writeln!(out, "|---|---:|---:|---:|");
    for s in summaries {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} |",
            s.target,
            s.boot_rss_mb
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "—".into()),
            s.run_rss_mb
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "—".into()),
            s.binary_size_mb
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "—".into()),
        );
    }

    // 5. Notes
    let any_notes = summaries.iter().any(|s| !s.notes.is_empty());
    if any_notes {
        let _ = writeln!(out, "\n## Notes\n");
        for s in summaries {
            for note in &s.notes {
                let _ = writeln!(out, "- **{}**: {note}", s.target);
            }
        }
    }
    out
}

/// Render a paired A/B statistical comparison between two runs (first target of each run, or named target).
pub fn render_compare_markdown(
    label_a: &str,
    label_b: &str,
    perf_a: Option<&TargetPerfResult>,
    perf_b: Option<&TargetPerfResult>,
    trials_a: &[TrialRecord],
    trials_b: &[TrialRecord],
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# mot-bench A/B Comparison: `{label_a}` vs `{label_b}`\n"
    );
    let _ = writeln!(
        out,
        "| Category | Metric | Baseline (`{label_a}`) | Candidate (`{label_b}`) | Delta / Ratio | Stat Test | Verdict |"
    );
    let _ = writeln!(out, "|---|---|---:|---:|---:|---:|:---:|");

    // Quality & Efficiency paired by task_id
    if !trials_a.is_empty() && !trials_b.is_empty() {
        let mut by_task_a: BTreeMap<&str, Vec<&TrialRecord>> = BTreeMap::new();
        let mut by_task_b: BTreeMap<&str, Vec<&TrialRecord>> = BTreeMap::new();
        for t in trials_a {
            by_task_a.entry(t.task_id.as_str()).or_default().push(t);
        }
        for t in trials_b {
            by_task_b.entry(t.task_id.as_str()).or_default().push(t);
        }
        let shared_tasks: Vec<&str> = by_task_a
            .keys()
            .filter(|k| by_task_b.contains_key(*k))
            .copied()
            .collect();

        if !shared_tasks.is_empty() {
            let pass_a: Vec<f64> = shared_tasks
                .iter()
                .map(|k| {
                    let v = &by_task_a[k];
                    v.iter().filter(|t| t.passed).count() as f64 / v.len() as f64
                })
                .collect();
            let pass_b: Vec<f64> = shared_tasks
                .iter()
                .map(|k| {
                    let v = &by_task_b[k];
                    v.iter().filter(|t| t.passed).count() as f64 / v.len() as f64
                })
                .collect();
            let mean_a = pass_a.iter().sum::<f64>() / pass_a.len() as f64;
            let mean_b = pass_b.iter().sum::<f64>() / pass_b.len() as f64;
            let ci = paired_bootstrap_ci_95(&pass_a, &pass_b);

            // McNemar counts on majority-pass per task
            let mut b_cnt = 0;
            let mut c_cnt = 0;
            for i in 0..shared_tasks.len() {
                let pa = pass_a[i] >= 0.5;
                let pb = pass_b[i] >= 0.5;
                if pa && !pb {
                    b_cnt += 1;
                } else if !pa && pb {
                    c_cnt += 1;
                }
            }
            let p_mcn = mcnemar_p_value(b_cnt, c_cnt);
            let verdict = classify_diff(mean_b - mean_a, Some(p_mcn), ci, false);
            let stat_str = match ci {
                Some((lo, hi)) => format!(
                    "95% CI [{:+.1}pp, {:+.1}pp], McNemar p={:.3}",
                    lo * 100.0,
                    hi * 100.0,
                    p_mcn
                ),
                None => format!("McNemar p={:.3}", p_mcn),
            };
            let _ = writeln!(
                out,
                "| Quality | pass@1 (n={} tasks) | {:.1}% | {:.1}% | {:+.1}pp | {} | {} |",
                shared_tasks.len(),
                mean_a * 100.0,
                mean_b * 100.0,
                (mean_b - mean_a) * 100.0,
                stat_str,
                fmt_verdict(verdict)
            );

            // Paired wall time (median per task -> Wilcoxon)
            let wall_a: Vec<f64> = shared_tasks
                .iter()
                .filter_map(|k| {
                    let vals: Vec<f64> = by_task_a[k]
                        .iter()
                        .filter_map(|t| t.wall_time_sec)
                        .collect();
                    SummaryStats::from_samples(&vals).map(|s| s.median)
                })
                .collect();
            let wall_b: Vec<f64> = shared_tasks
                .iter()
                .filter_map(|k| {
                    let vals: Vec<f64> = by_task_b[k]
                        .iter()
                        .filter_map(|t| t.wall_time_sec)
                        .collect();
                    SummaryStats::from_samples(&vals).map(|s| s.median)
                })
                .collect();
            if wall_a.len() == wall_b.len() && !wall_a.is_empty() {
                let med_a = SummaryStats::from_samples(&wall_a).unwrap().median;
                let med_b = SummaryStats::from_samples(&wall_b).unwrap().median;
                let p_w = wilcoxon_signed_rank_p_value(&wall_a, &wall_b);
                let verdict = classify_diff(med_b - med_a, p_w, None, true);
                let ratio = if med_b > 0.0 { med_a / med_b } else { 1.0 };
                let _ = writeln!(
                    out,
                    "| Speed | Task Wall Time (p50) | {:.2}s | {:.2}s | {:.2}× | {} | {} |",
                    med_a,
                    med_b,
                    ratio,
                    p_w.map(|p| format!("Wilcoxon p={p:.3}"))
                        .unwrap_or_else(|| "n<5".into()),
                    fmt_verdict(verdict)
                );
            }

            // Paired cost per task
            let cost_a: Vec<f64> = shared_tasks
                .iter()
                .map(|k| {
                    let v = &by_task_a[k];
                    v.iter().map(|t| t.estimated_usd).sum::<f64>() / v.len() as f64
                })
                .collect();
            let cost_b: Vec<f64> = shared_tasks
                .iter()
                .map(|k| {
                    let v = &by_task_b[k];
                    v.iter().map(|t| t.estimated_usd).sum::<f64>() / v.len() as f64
                })
                .collect();
            let avg_ca = cost_a.iter().sum::<f64>() / cost_a.len() as f64;
            let avg_cb = cost_b.iter().sum::<f64>() / cost_b.len() as f64;
            if avg_ca > 0.0 || avg_cb > 0.0 {
                let p_w = wilcoxon_signed_rank_p_value(&cost_a, &cost_b);
                let verdict = classify_diff(avg_cb - avg_ca, p_w, None, true);
                let pct = if avg_ca > 0.0 {
                    (avg_cb - avg_ca) / avg_ca * 100.0
                } else {
                    0.0
                };
                let _ = writeln!(
                    out,
                    "| Efficiency | Cost / task | ${avg_ca:.4} | ${avg_cb:.4} | {pct:+.1}% | {} | {} |",
                    p_w.map(|p| format!("Wilcoxon p={p:.3}"))
                        .unwrap_or_else(|| "n<5".into()),
                    fmt_verdict(verdict)
                );
            }
        }
    }

    // Speed & Footprint (unpaired local perf samples -> Mann-Whitney U)
    if let (Some(pa), Some(pb)) = (perf_a, perf_b) {
        append_perf_diff(
            &mut out,
            "Speed",
            "CLI Boot (p50)",
            "ms",
            &pa.boot_ms,
            &pb.boot_ms,
        );
        append_perf_diff(
            &mut out,
            "Speed",
            "TUI First-Paint (p50)",
            "ms",
            &pa.tui_first_paint_ms,
            &pb.tui_first_paint_ms,
        );
        append_perf_diff(
            &mut out,
            "Speed",
            "TTFT Overhead Mock (p50)",
            "ms",
            &pa.ttft_mock_ms,
            &pb.ttft_mock_ms,
        );
        append_perf_diff(
            &mut out,
            "Speed",
            "TTFT Live (p50)",
            "ms",
            &pa.ttft_live_ms,
            &pb.ttft_live_ms,
        );
        let boot_rss_a: Vec<f64> = pa
            .boot_rss_kb
            .iter()
            .map(|&kb| kb as f64 / 1024.0)
            .collect();
        let boot_rss_b: Vec<f64> = pb
            .boot_rss_kb
            .iter()
            .map(|&kb| kb as f64 / 1024.0)
            .collect();
        append_perf_diff(
            &mut out,
            "Footprint",
            "Boot RSS (p50)",
            "MB",
            &boot_rss_a,
            &boot_rss_b,
        );
        let run_rss_a: Vec<f64> = pa
            .ttft_mock_rss_kb
            .iter()
            .map(|&kb| kb as f64 / 1024.0)
            .collect();
        let run_rss_b: Vec<f64> = pb
            .ttft_mock_rss_kb
            .iter()
            .map(|&kb| kb as f64 / 1024.0)
            .collect();
        append_perf_diff(
            &mut out,
            "Footprint",
            "Run RSS (p50)",
            "MB",
            &run_rss_a,
            &run_rss_b,
        );
    }

    out
}

fn append_perf_diff(
    out: &mut String,
    category: &str,
    name: &str,
    unit: &str,
    a: &[f64],
    b: &[f64],
) {
    let Some(diff): Option<MetricDiff> = compare_unpaired(a, b, true) else {
        return;
    };
    let speedup = if diff.candidate > 1e-12 {
        format!("{:.2}×", diff.baseline / diff.candidate)
    } else {
        "—".into()
    };
    let stat = diff
        .p_value
        .map(|p| format!("MWU p={p:.3}"))
        .unwrap_or_else(|| "n<3".into());
    let _ = writeln!(
        out,
        "| {category} | {name} | {:.2} {unit} | {:.2} {unit} | {:+.2} {unit} ({speedup}) | {stat} | {} |",
        diff.baseline,
        diff.candidate,
        diff.delta,
        fmt_verdict(diff.verdict)
    );
}

fn fmt_ms_pair(s: &Option<SummaryStats>) -> String {
    match s {
        Some(v) => format!("{:.2} / {:.2} ms", v.median, v.p95),
        None => "—".into(),
    }
}

fn fmt_sec_p50_p90(s: &Option<SummaryStats>) -> String {
    match s {
        Some(v) => format!("{:.1} / {:.1} s", v.median, v.p90),
        None => "—".into(),
    }
}

fn fmt_verdict(v: DiffVerdict) -> &'static str {
    match v {
        DiffVerdict::Improved => "IMPROVED",
        DiffVerdict::Regressed => "REGRESSED",
        DiffVerdict::Unchanged => "UNCHANGED",
        DiffVerdict::Noise => "NOISE",
    }
}
