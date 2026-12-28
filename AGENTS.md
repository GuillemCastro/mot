# AGENTS.md

`mot` is a fast, lightweight, extensible AI agent harness in Rust.
Goals: sub-millisecond startup, minimal time-to-first-token, clean module boundaries, zero bloat.

## Workspace

| Crate | Package | Role |
|---|---|---|
| `crates/core` | `mot-core` | Headless agent loop, `AgentEvent` stream (`tokio::sync::mpsc`), `Provider` + `Tool` traits, `ToolRegistry`, `ToolContext`, session persistence (JSONL/SQLite in a directory the caller picks) |
| `crates/providers` | `mot-providers` | Streaming SSE clients (Anthropic, OpenAI-compatible, Gemini), one Cargo feature each; `CredentialStore` (OS keyring, service `mot`) and the UI-agnostic `AuthFlow` (API key, OAuth PKCE, logout, status) |
| `crates/tools-coding` | `mot-tools-coding` | `read`, `edit`, `write`, `bash`, `grep`, `glob` |
| `crates/tools-web` | `mot-tools-web` | `web_search`, `web_fetch`: thin tools that delegate to the first configured `Provider` with native web support (no third-party search APIs, no HTML scraping) |
| `crates/tools-mcp` | `mot-tools-mcp` | MCP client (stdio, Streamable HTTP, legacy SSE; OAuth with a loopback redirect for remote servers); tools named `mcp__<server>__<tool>` |
| `crates/skills` | `mot-skills` | `SKILL.md` frontmatter loader and skill index (the model opens skills with `read`) |
| `crates/tui` | `mot-tui` | `ratatui` + `crossterm` UI, driven only by `AgentEvent`s |
| `crates/cli` | `mot` (bin `mot`) | Config (`config.toml`), file locations (`paths.rs`: XDG on Linux and macOS, `%APPDATA%\mot` on Windows), `--prompt`, `--resume`, `--profile`, `login`/`logout`/`auth status`, TUI startup |

## Dependency rules

- `mot-core` depends on no other `mot-*` crate. No concrete tools, provider clients, HTTP, or terminal/UI code in it.
- `providers`, `tools-coding`, `tools-web`, `tools-mcp`, `skills`, `tui` depend on `mot-core` only. They never depend on each other.
- Only the `mot` crate wires crates together.
- Shared external dependencies are declared in root `[workspace.dependencies]` and referenced with `.workspace = true`. Add new ones deliberately; justify any heavy crate.

## Design rules

- TUI input is declarative: slash commands live in `commands.rs`, global shortcuts in the `keymap.rs` binding table (chord, `Action`, `When`). Handlers react to actions, never to raw chords, and `/help` is generated from both tables. The TUI is inline: no alternate screen and no mouse capture, so scrolling, text selection, copy and paste belong to the terminal. Settled transcript entries are written to the terminal's scrollback once; only a small live area (streaming tail, overlay, composer, status) is redrawn, using relative cursor movement only.
- Core is headless: everything observable flows out as `AgentEvent`; the TUI is a pure function of those events plus input state.
- Tools implement `mot_core::Tool` and are registered in `ToolRegistry` (`HashMap<String, Arc<dyn Tool>>`). Subagent tool sets come from `registry.subset(&allowed_tools)`.
- `read` prefixes lines `<line_num>:<4_char_xxhash> | <content>`. `edit` takes `anchors`, one `line:hash` for every line it replaces, verifies all of them against disk before mutating, and on mismatch returns fresh hashes without writing.
- Tools never limit their own output. Core truncates it and spills the rest to a file. The exception is `grep`, which shows only the text around the match on long lines.
- Startup budget: no work before first paint/first request that can be lazy. No eager network, no scanning at boot beyond config and skill index frontmatter. Providers behind feature flags; avoid large transitive deps.
- Never block the async runtime; use `tokio::process`/`tokio::fs` or `spawn_blocking`.
- Library crates use `thiserror`; only the `mot` crate uses `anyhow`. No `unwrap`/`expect` on fallible runtime paths.
- Cancellation via the token in `ToolContext`; tools must honor it.
- Credentials resolve env var, then OS keyring; only keyring OAuth logins are auto-refreshed. Secrets never appear in `Debug` output, logs or rendered text. `mot login` and the TUI's `/login` drive the same `AuthFlow`; the TUI reaches it only through `UiCommand`s answered by the `mot` crate.
- Web access is a provider capability (`Provider::supports_web_search`/`web_fetch`), exposed to the model only through tools in `ToolRegistry`; `AgentLoop` knows nothing about it.

- User-facing text (CLI output, prompts, error messages, TUI strings, README) uses no em dashes and no semicolons. Write shorter sentences instead.

## Workflow

- Build milestone by milestone; each ends with `cargo check --workspace` (and `cargo test --workspace` once tests exist) green.
- `cargo fmt --all` and `cargo clippy --workspace --all-targets` clean before commit.
- Tests: deterministic, isolated, no network. Test behavior, not wiring.
- CI (`.github/workflows/ci.yml`) runs on PRs, on pushes to `main`, and before each release.
- Secrets live in env vars or `.env` (git-ignored); never commit them.

## Commits & PRs

- Never commit (or push) unless the user explicitly asks. Leave finished work staged (`git add`) or in the working tree, and wait to be told to commit.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/): `type(scope): summary`, e.g. `feat(providers): add Gemini streaming`. Types: `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `build`, `ci`, `chore`. Scope is the crate (`core`, `providers`, `tools-coding`, `tools-mcp`, `skills`, `tui`, `cli`) and may be omitted for workspace-wide changes. Mark breaking changes with `!` and a `BREAKING CHANGE:` footer.
- PRs are always squash-merged into `main`, so the PR title becomes the commit message on `main`: it must be a valid Conventional Commit, and the PR description becomes the commit body.
