//! Standard statistical summaries, significance tests, and Pareto frontiers.
//!
//! Zero custom composite weights: implements standard estimators used by
//! Terminal-Bench, SWE-bench, HumanEval/Codex, τ-bench, and hyperfine.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SummaryStats {
    pub n: usize,
    pub mean: f64,
    pub median: f64,
    pub iqr: f64,
    pub p90: f64,
    pub p95: f64,
    pub min: f64,
    pub max: f64,
}

impl SummaryStats {
    pub fn from_samples(samples: &[f64]) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        let mut sorted: Vec<f64> = samples.iter().copied().filter(|x| x.is_finite()).collect();
        if sorted.is_empty() {
            return None;
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let mean = sorted.iter().sum::<f64>() / n as f64;
        let q25 = percentile(&sorted, 0.25);
        let median = percentile(&sorted, 0.50);
        let q75 = percentile(&sorted, 0.75);
        let p90 = percentile(&sorted, 0.90);
        let p95 = percentile(&sorted, 0.95);
        Some(Self {
            n,
            mean,
            median,
            iqr: q75 - q25,
            p90,
            p95,
            min: sorted[0],
            max: sorted[n - 1],
        })
    }
}

/// Linear-interpolated percentile on a sorted non-empty slice (`p` in `[0.0, 1.0]`).
pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - lo as f64;
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// Unbiased `pass@k` estimator (Chen et al., 2021 — Codex / HumanEval standard):
/// given `n` total trials of a task with `c` passing trials, returns the probability
/// that at least one of `k` randomly drawn trials passes.
pub fn unbiased_pass_at_k(n: usize, c: usize, k: usize) -> f64 {
    if n == 0 || k == 0 {
        return 0.0;
    }
    let k = k.min(n);
    if n.saturating_sub(c) < k {
        return 1.0;
    }
    let mut prob_all_fail = 1.0;
    for i in 0..k {
        prob_all_fail *= (n - c - i) as f64 / (n - i) as f64;
    }
    1.0 - prob_all_fail
}

/// Unbiased `pass^k` estimator (τ-bench reliability standard):
/// probability that all `k` randomly drawn trials of a task pass.
pub fn unbiased_pass_pow_k(n: usize, c: usize, k: usize) -> f64 {
    if n == 0 || k == 0 || c < k.min(n) {
        return 0.0;
    }
    let k = k.min(n);
    let mut prob_all_pass = 1.0;
    for i in 0..k {
        prob_all_pass *= (c - i) as f64 / (n - i) as f64;
    }
    prob_all_pass
}

/// Wilson score 95% confidence interval for a proportion `p = successes / total`.
/// Returns `(lower, upper)` in `[0.0, 1.0]`.
pub fn wilson_ci_95(successes: f64, total: f64) -> (f64, f64) {
    if total <= 0.0 {
        return (0.0, 0.0);
    }
    let z = 1.959_963_984_540_054;
    let z2 = z * z;
    let p = (successes / total).clamp(0.0, 1.0);
    let denom = 1.0 + z2 / total;
    let center = (p + z2 / (2.0 * total)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) / total) + z2 / (4.0 * total * total)).sqrt();
    (
        (center - half).clamp(0.0, 1.0),
        (center + half).clamp(0.0, 1.0),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DiffVerdict {
    Improved,
    Regressed,
    Unchanged,
    Noise,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricDiff {
    pub baseline: f64,
    pub candidate: f64,
    pub delta: f64,
    pub ratio: Option<f64>,
    pub p_value: Option<f64>,
    pub ci95: Option<(f64, f64)>,
    pub verdict: DiffVerdict,
}

/// Deterministic paired bootstrap 95% CI for `mean(candidate) - mean(baseline)`.
pub fn paired_bootstrap_ci_95(baseline: &[f64], candidate: &[f64]) -> Option<(f64, f64)> {
    let n = baseline.len().min(candidate.len());
    if n == 0 {
        return None;
    }
    let diffs: Vec<f64> = (0..n).map(|i| candidate[i] - baseline[i]).collect();
    let mut rng = StdRng::seed_from_u64(0x5EED_BEEF_1234_5678);
    let iters = 2000;
    let mut means = Vec::with_capacity(iters);
    for _ in 0..iters {
        let mut sum = 0.0;
        for _ in 0..n {
            let idx = rng.random_range(0..n);
            sum += diffs[idx];
        }
        means.push(sum / n as f64);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    Some((percentile(&means, 0.025), percentile(&means, 0.975)))
}

/// Two-sided McNemar's test (continuity-corrected chi-squared) for paired binary outcomes.
/// `b` = baseline passed, candidate failed; `c` = baseline failed, candidate passed.
pub fn mcnemar_p_value(b: usize, c: usize) -> f64 {
    let discordant = (b + c) as f64;
    if discordant == 0.0 {
        return 1.0;
    }
    let diff = (b as f64 - c as f64).abs();
    let chi2 = ((diff - 1.0).max(0.0)).powi(2) / discordant;
    // For df = 1, P(Chi2 >= x) = erfc(sqrt(x / 2)).
    erfc((chi2 / 2.0).sqrt())
}

/// Two-sided Wilcoxon signed-rank test (normal approximation) on paired samples.
pub fn wilcoxon_signed_rank_p_value(a: &[f64], b: &[f64]) -> Option<f64> {
    let n = a.len().min(b.len());
    let mut diffs: Vec<(f64, f64)> = (0..n)
        .map(|i| b[i] - a[i])
        .filter(|d| d.abs() > 1e-12)
        .map(|d| (d.abs(), d.signum()))
        .collect();
    let m = diffs.len();
    if m < 5 {
        return None;
    }
    diffs.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut w_pos = 0.0;
    let mut i = 0;
    while i < m {
        let mut j = i + 1;
        while j < m && (diffs[j].0 - diffs[i].0).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = (i + 1 + j) as f64 / 2.0;
        for item in &diffs[i..j] {
            if item.1 > 0.0 {
                w_pos += avg_rank;
            }
        }
        i = j;
    }
    let m_f = m as f64;
    let mean_w = m_f * (m_f + 1.0) / 4.0;
    let std_w = (m_f * (m_f + 1.0) * (2.0 * m_f + 1.0) / 24.0).sqrt();
    if std_w <= 0.0 {
        return Some(1.0);
    }
    let z = ((w_pos - mean_w).abs() - 0.5).max(0.0) / std_w;
    Some(erfc(z / std::f64::consts::SQRT_2))
}

/// Two-sided Mann-Whitney U test (normal approximation) for unpaired samples (e.g. perf runs).
pub fn mann_whitney_u_p_value(a: &[f64], b: &[f64]) -> Option<f64> {
    let n1 = a.len();
    let n2 = b.len();
    if n1 < 3 || n2 < 3 {
        return None;
    }
    let mut combined: Vec<(f64, usize)> = Vec::with_capacity(n1 + n2);
    for &x in a {
        combined.push((x, 0));
    }
    for &x in b {
        combined.push((x, 1));
    }
    combined.sort_by(|x, y| x.0.total_cmp(&y.0));

    let mut rank_sum_a = 0.0;
    let mut i = 0;
    while i < combined.len() {
        let mut j = i + 1;
        while j < combined.len() && (combined[j].0 - combined[i].0).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = (i + 1 + j) as f64 / 2.0;
        for item in &combined[i..j] {
            if item.1 == 0 {
                rank_sum_a += avg_rank;
            }
        }
        i = j;
    }

    let n1_f = n1 as f64;
    let n2_f = n2 as f64;
    let u1 = rank_sum_a - n1_f * (n1_f + 1.0) / 2.0;
    let mean_u = n1_f * n2_f / 2.0;
    let std_u = (n1_f * n2_f * (n1_f + n2_f + 1.0) / 12.0).sqrt();
    if std_u <= 0.0 {
        return Some(1.0);
    }
    let z = ((u1 - mean_u).abs() - 0.5).max(0.0) / std_u;
    Some(erfc(z / std::f64::consts::SQRT_2))
}

/// Compare two unpaired continuous sample sets (e.g. boot time or TTFT, where `lower_is_better`).
pub fn compare_unpaired(
    baseline: &[f64],
    candidate: &[f64],
    lower_is_better: bool,
) -> Option<MetricDiff> {
    let b = SummaryStats::from_samples(baseline)?;
    let c = SummaryStats::from_samples(candidate)?;
    let delta = c.median - b.median;
    let ratio = if b.median.abs() > 1e-12 {
        Some(c.median / b.median)
    } else {
        None
    };
    let p_value = mann_whitney_u_p_value(baseline, candidate);
    let verdict = classify_diff(delta, p_value, None, lower_is_better);
    Some(MetricDiff {
        baseline: b.median,
        candidate: c.median,
        delta,
        ratio,
        p_value,
        ci95: None,
        verdict,
    })
}

pub fn classify_diff(
    delta: f64,
    p_value: Option<f64>,
    ci95: Option<(f64, f64)>,
    lower_is_better: bool,
) -> DiffVerdict {
    if delta.abs() <= 1e-9 {
        return DiffVerdict::Unchanged;
    }
    let ci_excludes_zero = ci95.is_some_and(|(lo, hi)| lo > 0.0 || hi < 0.0);
    let p_sig = p_value.is_some_and(|p| p < 0.05);
    if !(p_sig || ci_excludes_zero) {
        return DiffVerdict::Noise;
    }
    let improved = if lower_is_better {
        delta < 0.0
    } else {
        delta > 0.0
    };
    if improved {
        DiffVerdict::Improved
    } else {
        DiffVerdict::Regressed
    }
}

/// 2D Pareto frontier for `(id, maximize_quality, minimize_cost_or_time)`.
/// Returns the IDs of all non-dominated items.
pub fn pareto_frontier(points: &[(String, f64, f64)]) -> Vec<String> {
    let mut frontier = Vec::new();
    for (i, (id, q_i, c_i)) in points.iter().enumerate() {
        let dominated = points.iter().enumerate().any(|(j, (_, q_j, c_j))| {
            i != j && *q_j >= *q_i && *c_j <= *c_i && (*q_j > *q_i || *c_j < *c_i)
        });
        if !dominated {
            frontier.push(id.clone());
        }
    }
    frontier
}

/// Abramowitz & Stegun 7.1.26 complementary error function approximation (max error ~1.5e-7).
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let ans = t
        * (-z * z - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 { ans } else { 2.0 - ans }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_at_k_and_pass_pow_k_match_definitions() {
        assert!((unbiased_pass_at_k(5, 1, 1) - 0.2).abs() < 1e-9);
        assert!((unbiased_pass_at_k(5, 5, 3) - 1.0).abs() < 1e-9);
        assert!((unbiased_pass_pow_k(5, 5, 5) - 1.0).abs() < 1e-9);
        assert!((unbiased_pass_pow_k(5, 4, 5) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn mann_whitney_detects_clear_speedup() {
        let base = vec![100.0, 102.0, 99.0, 101.0, 103.0, 98.0];
        let cand = vec![20.0, 21.0, 19.0, 22.0, 20.5, 19.5];
        let diff = compare_unpaired(&base, &cand, true).unwrap();
        assert_eq!(diff.verdict, DiffVerdict::Improved);
        assert!(diff.p_value.unwrap() < 0.01);
    }

    #[test]
    fn pareto_frontier_identifies_non_dominated_harnesses() {
        let pts = vec![
            ("mot".into(), 0.80, 0.25),
            ("claude".into(), 0.85, 0.60),
            ("slow_expensive".into(), 0.75, 0.70),
        ];
        let front = pareto_frontier(&pts);
        assert_eq!(front, vec!["mot".to_string(), "claude".to_string()]);
    }
}
