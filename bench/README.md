# `mot-bench`

Standards-based benchmarking harness for `mot` and competing AI coding-agent harnesses (`claude`, `pi`, `omp`, `agy`) on the same Anthropic model.

## Architecture

- **Layer 1 (`mot-bench perf`)**: Local host micro-benchmarks (`hyperfine`-style warmup + $N$ runs, isolated empty `HOME`/`XDG_*`):
  - CLI boot time (`--version`, median / p95 / IQR)
  - Interactive TUI first-paint latency (Linux PTY)
  - Deterministic mock-API TTFT (local loopback mock Anthropic SSE server with 0ms delay — measures pure harness overhead)
  - Optional interleaved live-API TTFT
  - Peak RSS (`wait4` `ru_maxrss`) and binary size
- **Layer 2 (`mot-bench run`)**: Containerized agentic quality via **Harbor / Terminal-Bench** + **ATIF v1.2** trajectories + a transparent local Anthropic recording proxy (`ANTHROPIC_BASE_URL`) for apples-to-apples token counts, prompt cache hit rates, Turn-1 prompt size, and USD cost.
- **100% Standard Reporting**: Independent per-category tables (`Quality`, `Speed`, `Efficiency`, `Footprint`), Pareto frontiers (Quality vs. Cost, Quality vs. Wall Time), and paired non-parametric statistical tests (`mot-bench compare`: bootstrap 95% CI, McNemar, Wilcoxon signed-rank, Mann-Whitney U).

## Quick Start

```bash
# 1. Build mot (release) and mot-bench
cargo build --release -p mot
cargo build --release --manifest-path bench/Cargo.toml

# 2. Fast local perf benchmark on mot (seconds, $0 API cost)
./bench/target/release/mot-bench perf --target mot=./target/release/mot

# 3. Compare two local mot builds on perf (or full runs)
./bench/target/release/mot-bench compare bench/results/<run-a> bench/results/<run-b>

# 4. Run the Harbor smoke suite (requires Docker/Podman, uv, and ANTHROPIC_API_KEY)
./bench/target/release/mot-bench run --profile bench/profiles/smoke.toml

# 5. Cross-harness comparison on the exact same Anthropic model
./bench/target/release/mot-bench run --profile bench/profiles/cross-harness.toml \
  --model claude-sonnet-4-5-20250929

# 6. Full Terminal-Bench 2.0 dataset
./bench/target/release/mot-bench run --profile bench/profiles/cross-harness.toml \
  --dataset terminal-bench@2.0
```
