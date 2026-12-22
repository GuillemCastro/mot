//! Session statistics for `/stats`, folded from `AgentEvent`s.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use mot_core::{ContextSizes, ModelRef, Usage};

/// Generations shorter than this give a meaningless tokens/s.
const MIN_GEN: Duration = Duration::from_millis(50);

/// Rough bytes per token, used when the provider reports no prompt tokens.
pub const BYTES_PER_TOKEN: usize = 4;

/// Request sections in the order the API sees them. Prompt caching matches a
/// strict prefix, so earlier sections are cached first.
pub const SECTIONS: [&str; 5] = [
    "tool definitions",
    "system prompt",
    "AGENTS.md + skills",
    "conversation",
    "tool output",
];

/// Tokens a section sent over the session and how many of them hit the cache.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Burn {
    pub total: f64,
    pub cached: f64,
}

#[derive(Debug, Default)]
pub struct Stats {
    pub turns: u32,
    pub tool_calls: u32,
    pub tool_errors: u32,
    pending_tools: HashMap<String, String>,
    tool_counts: HashMap<String, u32>,
    pub ttft_last: Option<Duration>,
    pub ttft_total: Duration,
    pub ttft_n: u32,
    /// Local time before the latest request went out.
    pub harness_last: Option<Duration>,
    pub tps_last: Option<f64>,
    gen_total: Duration,
    gen_tokens: u64,
    /// Per section, in `SECTIONS` order.
    pub burn: [Burn; 5],
    /// Total input tokens of the latest completed request.
    pub latest_in: Option<u64>,
    /// Context window of a model, once the backend has told us.
    pub window: Option<(ModelRef, u32)>,
    context: ContextSizes,
    turn_start: Option<Instant>,
    first_delta: Option<Instant>,
    last_delta: Option<Instant>,
}

/// Sections of a request as bytes, in `SECTIONS` order.
fn prefix_bytes(c: &ContextSizes) -> [usize; 5] {
    [
        c.tools,
        c.system,
        c.project_context,
        c.conversation,
        c.tool_output,
    ]
}

/// Total input tokens: uncached, cache reads and cache writes.
pub fn total_in(u: &Usage) -> u64 {
    u64::from(u.input_tokens) + u64::from(u.cache_read_tokens) + u64::from(u.cache_write_tokens)
}

impl Stats {
    pub fn turn_started(&mut self, context: ContextSizes) {
        self.turn_start = Some(Instant::now());
        self.first_delta = None;
        self.last_delta = None;
        self.harness_last = None;
        self.context = context;
    }

    pub fn request_sent(&mut self, harness: Duration) {
        self.harness_last = Some(harness);
    }

    /// The request goes out again after `delay`. The wait is not the model's
    /// latency, so time to first token counts from the retry.
    pub fn rate_limited(&mut self, delay: Duration) {
        self.turn_start = Some(Instant::now() + delay);
    }

    /// Text or thinking arrived.
    pub fn delta(&mut self) {
        let now = Instant::now();
        if self.first_delta.is_none() {
            self.first_delta = Some(now);
            if let Some(start) = self.turn_start {
                let ttft = now.duration_since(start);
                self.ttft_last = Some(ttft);
                self.ttft_total += ttft;
                self.ttft_n += 1;
            }
        }
        self.last_delta = Some(now);
    }

    pub fn turn_completed(&mut self, usage: &Usage) {
        self.turns += 1;
        if let (Some(first), Some(last)) = (self.first_delta, self.last_delta) {
            let gen_time = last.duration_since(first);
            if gen_time >= MIN_GEN && usage.output_tokens > 0 {
                self.tps_last = Some(f64::from(usage.output_tokens) / gen_time.as_secs_f64());
                self.gen_total += gen_time;
                self.gen_tokens += u64::from(usage.output_tokens);
            }
        }
        let input = total_in(usage);
        if input > 0 {
            self.latest_in = Some(input);
        }
        self.account(usage);
    }

    /// Spread this request's input over the sections, then hand out its cache
    /// reads front to back: a cache hit always covers a prefix.
    fn account(&mut self, usage: &Usage) {
        let bytes = prefix_bytes(&self.context);
        let sum: usize = bytes.iter().sum();
        if sum == 0 {
            return;
        }
        let input = total_in(usage);
        let scale = if input > 0 {
            input as f64 / sum as f64
        } else {
            1.0 / BYTES_PER_TOKEN as f64
        };
        let mut cache_left = f64::from(usage.cache_read_tokens);
        for (burn, b) in self.burn.iter_mut().zip(bytes) {
            let tokens = b as f64 * scale;
            let cached = cache_left.min(tokens);
            cache_left -= cached;
            burn.total += tokens;
            burn.cached += cached;
        }
    }

    pub fn tool_started(&mut self, id: &str, name: &str) {
        self.pending_tools.insert(id.to_string(), name.to_string());
    }

    pub fn tool_finished(&mut self, id: &str, is_error: bool) {
        self.tool_calls += 1;
        self.tool_errors += u32::from(is_error);
        if let Some(name) = self.pending_tools.remove(id) {
            *self.tool_counts.entry(name).or_default() += 1;
        }
    }

    /// Calls per tool, most used first.
    pub fn tool_breakdown(&self) -> Vec<(&str, u32)> {
        let mut v: Vec<_> = self
            .tool_counts
            .iter()
            .map(|(k, n)| (k.as_str(), *n))
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        v
    }

    pub fn ttft_avg(&self) -> Option<Duration> {
        (self.ttft_n > 0).then(|| self.ttft_total / self.ttft_n)
    }

    pub fn tps_avg(&self) -> Option<f64> {
        (self.gen_total > Duration::ZERO)
            .then(|| self.gen_tokens as f64 / self.gen_total.as_secs_f64())
    }

    /// Context window of `model`, if known.
    pub fn window_of(&self, model: Option<&ModelRef>) -> Option<u32> {
        match (&self.window, model) {
            (Some((m, w)), Some(cur)) if m == cur => Some(*w),
            _ => None,
        }
    }
}

/// Cache hit rate in percent: tokens read from cache over all input tokens.
pub fn cache_hit_rate(u: &Usage) -> Option<f64> {
    let total = total_in(u);
    (total > 0).then(|| u64::from(u.cache_read_tokens) as f64 * 100.0 / total as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(input: u32, read: u32, write: u32) -> Usage {
        Usage {
            input_tokens: input,
            output_tokens: 5,
            cache_read_tokens: read,
            cache_write_tokens: write,
        }
    }

    #[test]
    fn hit_rate_counts_cache_reads_over_all_input_tokens() {
        assert_eq!(cache_hit_rate(&usage(100, 300, 0)), Some(75.0));
        assert_eq!(cache_hit_rate(&Usage::default()), None);
        assert_eq!(total_in(&usage(1, 2, 3)), 6);
    }

    #[test]
    fn cache_reads_cover_a_prefix_of_the_sections() {
        let mut s = Stats::default();
        // 10 + 10 + 0 + 20 + 60 bytes, 100 input tokens, 30 of them cached.
        s.turn_started(ContextSizes {
            tools: 10,
            system: 10,
            project_context: 0,
            conversation: 20,
            tool_output: 60,
        });
        s.turn_completed(&usage(70, 30, 0));
        let cached: Vec<f64> = s.burn.iter().map(|b| b.cached).collect();
        let total: Vec<f64> = s.burn.iter().map(|b| b.total).collect();
        assert_eq!(total, [10.0, 10.0, 0.0, 20.0, 60.0]);
        assert_eq!(cached, [10.0, 10.0, 0.0, 10.0, 0.0]);
        assert_eq!(s.latest_in, Some(100));
    }

    #[test]
    fn latest_input_is_the_last_request_only() {
        let mut s = Stats::default();
        s.turn_started(ContextSizes {
            tools: 40,
            ..ContextSizes::default()
        });
        s.turn_completed(&usage(10, 50, 900));
        s.turn_started(ContextSizes {
            tools: 40,
            ..ContextSizes::default()
        });
        s.turn_completed(&usage(20, 940, 5));
        assert_eq!(s.latest_in, Some(965));
    }

    #[test]
    fn burn_accumulates_every_request() {
        let mut s = Stats::default();
        s.turn_started(ContextSizes {
            tools: 40,
            ..ContextSizes::default()
        });
        s.turn_completed(&usage(10, 0, 0));
        s.turn_started(ContextSizes {
            tools: 40,
            ..ContextSizes::default()
        });
        s.turn_completed(&usage(2, 8, 0));
        assert_eq!(
            s.burn[0],
            Burn {
                total: 20.0,
                cached: 8.0
            }
        );
    }

    #[test]
    fn tool_calls_are_counted_by_name() {
        let mut s = Stats::default();
        for (id, name, err) in [
            ("1", "read", false),
            ("2", "bash", true),
            ("3", "read", false),
        ] {
            s.tool_started(id, name);
            s.tool_finished(id, err);
        }
        assert_eq!((s.tool_calls, s.tool_errors), (3, 1));
        assert_eq!(s.tool_breakdown(), [("read", 2), ("bash", 1)]);
    }

    #[test]
    fn first_delta_sets_ttft_once() {
        let mut s = Stats::default();
        s.turn_started(ContextSizes::default());
        s.request_sent(Duration::from_millis(3));
        s.delta();
        s.delta();
        assert_eq!(s.ttft_n, 1);
        assert!(s.ttft_last.is_some());
        assert_eq!(s.harness_last, Some(Duration::from_millis(3)));
    }
}
