<div align="center">

<h1>mot</h1>

<p>A terminal coding agent in Rust: streaming TUI, headless mode, hash-anchored file edits, and a headless core you can embed.</p>

<p>
  <img alt="Rust 1.88+" src="https://img.shields.io/badge/rust-1.88%2B-18181b?style=flat-square&logo=rust&logoColor=white">
  <img alt="Edition 2024" src="https://img.shields.io/badge/edition-2024-27272a?style=flat-square">
  <img alt="Version 0.1.0" src="https://img.shields.io/badge/version-0.1.0-27272a?style=flat-square">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-18181b?style=flat-square">
</p>

<p>
  <a href="#quick-start">Quick Start</a> •
  <a href="#features">Features</a> •
  <a href="#usage">Usage</a> •
  <a href="#configuration">Configuration</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#development">Development</a>
</p>

</div>

```bash
mot --prompt "which crate owns the session format?"    # answer streams to stdout
mot -p "summarize the open TODOs" > answer.md           # tool calls and token usage stay on stderr
```

Tool calls are reported on stderr as `[tool] summary` (for example `[read] crates/core/src/session.rs`), followed by a final `tokens: N in, M out` line, so redirecting stdout captures only the answer.

---

## Quick Start

Requires Rust 1.88 or newer.

```bash
# install the `mot` binary
cargo install --git https://github.com/GuillemCastro/mot mot

# or build from a checkout
git clone https://github.com/GuillemCastro/mot && cd mot
cargo build --release          # binary: target/release/mot
```

Sign in, then start the interactive UI:

```bash
mot login        # Claude Pro/Max (browser OAuth) or an API key, stored in the OS keyring
mot              # opens the terminal UI in the current directory
```

Or skip the keyring and use an environment variable:

```bash
export ANTHROPIC_API_KEY=<your Anthropic Console key>
mot --prompt "summarize the open TODOs in this repo"
```

---

## Features

<table>
<tr>
<td width="50%" valign="top">

**⚡ Lean startup**
Single-threaded runtime for `--prompt`, no network or directory scanning at boot. Release builds use fat LTO, one codegen unit, `panic = "abort"`, and strip symbols.

</td>
<td width="50%" valign="top">

**🧷 Hash-anchored edits**
`read` and `grep` print `line:hash | content`. `edit` takes `start_anchor`/`end_anchor`, re-verifies them against disk, and on mismatch writes nothing and returns fresh anchors.

</td>
</tr>
<tr>
<td valign="top">

**🖥️ Interactive TUI**
`ratatui` UI driven purely by agent events: streaming markdown, collapsible tool and thinking blocks, slash commands with fuzzy autocomplete, model picker, input history.

</td>
<td valign="top">

**📜 Headless mode**
`mot --prompt "..."` runs one prompt to completion. Ctrl+C cancels gracefully, a second one exits with status 130.

</td>
</tr>
<tr>
<td valign="top">

**🛠️ Native coding tools**
`read`, `edit`, `write`, `bash`, `grep`, `glob`, all in-process on `memchr`, `xxhash-rust`, `ignore` and `grep-*`. `bash` runs in its own process group and is killed whole on timeout or cancel (Unix only).

</td>
<td valign="top">

**🌐 Provider-native web access**
`web_search` and `web_fetch` do no HTTP themselves: they delegate to the first configured provider that supports them (Anthropic's server-side web tools). Registered only when a provider can serve them.

</td>
</tr>
<tr>
<td valign="top">

**🔐 Credentials in the OS keyring**
macOS Keychain, Windows Credential Manager, Linux keyutils/Secret Service. OAuth logins refresh automatically; secrets are redacted from `Debug` output.

</td>
<td valign="top">

**💾 Resumable sessions**
Every conversation is an append-only JSONL file. A crash can only leave an unterminated last line, which readers ignore. Reopen with `mot --resume <id>`.

</td>
</tr>
</table>

---

## Usage

```bash
mot                                  # interactive UI
mot --resume <SESSION_ID>            # reopen a saved session in the UI
mot -p "explain crates/core/src/agent.rs"
mot -p "add a --verbose flag" -m claude-sonnet-5-5 --max-turns 20
mot models                           # list available models
mot auth status                      # where each credential comes from (never prints secrets)
mot logout --all                     # remove every stored credential
```

`mot` with no `--prompt` needs a terminal on stdin and stdout; otherwise it exits with an error pointing at `--prompt`. On exit from the UI, `mot` prints `Resume this session with: mot --resume <id>` when anything was saved.

### Interactive keys and commands

| Key | Action |
|---|---|
| `Enter` | send |
| `Alt+Enter` / `Shift+Enter` | newline |
| `Up` / `Down` | input history (on first / last line) |
| `Esc` | cancel the running turn |
| `Ctrl+C` | cancel the running turn (never quits) |
| `Ctrl+D` | quit when the input is empty, otherwise delete forward |
| `Tab` / `Shift+Tab` | select a tool or thinking block (empty input) |
| `Enter` / `Ctrl+O` / click | expand or collapse the selected block |
| `PageUp` / `PageDown` / wheel | scroll the transcript |
| `Ctrl+End` | jump to the latest output |
| `//text` | send a message that starts with `/` |

| Command | Description |
|---|---|
| `/model [filter]` | switch the active model |
| `/clear` | clear the conversation and start a new session |
| `/tools` | list the registered tools |
| `/login` | sign in to a provider (OAuth or API key) |
| `/logout` | remove a stored credential |
| `/help` | show commands and key bindings |
| `/quit` | exit (`/exit` also works) |

<details>
<summary><b>CLI reference</b></summary>

<br>

| Flag / command | Description |
|---|---|
| `-p, --prompt <TEXT>` | Run non-interactively and stream the reply to stdout. Must be non-empty. |
| `-m, --model <MODEL>` | Model to use. Default: `claude-sonnet-5-5`. |
| `--max-turns <N>` | Maximum model requests per run (`N >= 1`). Default: `50`. |
| `--resume <SESSION_ID>` | Reopen a session in the interactive UI. Conflicts with `--prompt`. |
| `-V, --version` / `-h, --help` | Version / help. |
| `mot models` | Print provider, id, name, context window and max output for each model. Uses the live API list, and falls back to a built-in list (with a note on stderr) if that fails. |
| `mot login [provider]` | Sign in; provider defaults to `anthropic`. Choose browser OAuth (PKCE, paste back the `CODE#STATE` string) or an API key (read without echo). |
| `mot logout [provider]` | Remove one provider's credentials from the keyring. |
| `mot logout --all` | Remove every provider's credentials. Conflicts with `provider`. |
| `mot auth status` | Show each provider's credential source. Never prints secrets. |

Precedence for model and max turns: command line, then config file, then built-in default.

Exit codes: `0` success, `1` failure, `130` cancelled.

</details>

---

## Configuration

Everything is optional. `mot` reads `$XDG_CONFIG_HOME/mot/config.toml`, else `~/.config/mot/config.toml`. A missing file means defaults; unknown keys are rejected, so typos fail loudly and the error names the file.

```toml
model = "claude-sonnet-5-5"   # default model
max_turns = 50                # max model requests per run (>= 1)

[web]
model = "claude-haiku-5-5"    # model for web_search/web_fetch on the active provider
                              # (default: the session model)

[[web.providers]]             # extra providers, tried after the active one
kind = "anthropic"            # only "anthropic" is supported
model = "claude-sonnet-5-5"   # required
api_key_env = "MY_ANTHROPIC_KEY"   # optional: env var holding this provider's key/token
base_url = "https://proxy.example.com"   # optional
```

<details>
<summary><b>Credentials, environment variables and file locations</b></summary>

<br>

**Anthropic credential lookup**, first match wins:

1. `ANTHROPIC_OAUTH_TOKEN` (subscription OAuth token), then `ANTHROPIC_API_KEY`. A value starting with `sk-ant-oat` is treated as OAuth and sent as a Bearer token; anything else is sent as `x-api-key`.
2. The OS keyring entry written by `mot login` (service `mot`, account `anthropic`). Only these logins are refreshed automatically, shortly before expiry.
3. `~/.claude/.credentials.json` (`claudeAiOauth.accessToken`, written by Claude Code), only if nothing above exists. It is never refreshed by `mot`, because rotating its refresh token would sign Claude Code out.

| Variable | Purpose |
|---|---|
| `ANTHROPIC_OAUTH_TOKEN` | Anthropic subscription OAuth token |
| `ANTHROPIC_API_KEY` | Anthropic Console API key |
| `ANTHROPIC_BASE_URL` | Override the API origin for the active provider |
| `XDG_CONFIG_HOME` | Config directory base (fallback: `$HOME/.config`) |
| `XDG_DATA_HOME` | Data directory base (fallback: `$HOME/.local/share`) |

| Path | Contents |
|---|---|
| `~/.config/mot/config.toml` | Optional config |
| `~/.local/share/mot/sessions/<id>.jsonl` | One session per file: a header record (`version`, `id`, `created_at`, `cwd`), then one message per line |

</details>

<details>
<summary><b>Tool reference</b></summary>

<br>

| Tool | Parameters | Notes |
|---|---|---|
| `read` | `path`, `offset` (1-indexed), `limit` (default 500, max 10000) | Lines as `<line>:<hash> \| <content>` |
| `edit` | `path`, `start_anchor`, `end_anchor`, `replacement` | Anchors are `line:hash`; verified against disk before writing; empty `replacement` deletes the range |
| `write` | `path`, `content` | Creates or atomically overwrites a file |
| `bash` | `command`, `timeout_secs` (max 3600) | Own process group; stdout and stderr interleaved; Unix only |
| `grep` | `pattern`, `path`, `glob`, `case_sensitive` | In-process regex search; output carries edit-ready anchors |
| `glob` | `pattern`, `path`, `sort` (`modified` \| `name`), `max_results` (default 200) | Honors `.gitignore` |
| `web_search` | `query` | Delegated to a provider with native web search |
| `web_fetch` | `url` | Delegated to a provider with native web fetch |

Tool results from the web tools are capped at 100,000 characters.

</details>

---

## Architecture

`mot-core` owns the agent loop and knows nothing about terminals, HTTP, or concrete tools. Everything observable leaves it as an `AgentEvent` on a `tokio` channel; the TUI and the headless printer are both just consumers of that stream.

```mermaid
flowchart LR
    U([user]) --> CLI["mot (cli)<br/>config · flags · wiring"]
    CLI --> TUI["mot-tui<br/>ratatui"]
    CLI --> HL["headless<br/>stdout / stderr"]
    TUI -- "input" --> LOOP
    HL -- "prompt" --> LOOP
    subgraph core ["mot-core"]
        LOOP["AgentLoop"] -- "ChatRequest" --> P["Provider trait"]
        P -- "StreamChunk" --> LOOP
        LOOP -- "tool_use" --> REG["ToolRegistry"]
        LOOP -- "append" --> SES[("JSONL session")]
    end
    P --> ANT["mot-providers<br/>Anthropic SSE"]
    REG --> CODE["mot-tools-coding<br/>read edit write bash grep glob"]
    REG --> WEB["mot-tools-web<br/>web_search web_fetch"]
    WEB -. "delegates" .-> P
    LOOP == "AgentEvent" ==> TUI
    LOOP == "AgentEvent" ==> HL
```

Each turn streams one model response, executes the requested tools through the registry, appends the results, and repeats until the model stops asking for tools, `max_turns` is reached, or the run is cancelled. Tools receive a `CancellationToken` through `ToolContext` and must honor it. `AgentEvent::RunFinished` is always the last event of a run.

<details>
<summary><b>Workspace layout</b></summary>

<br>

| Crate | Package | Role |
|---|---|---|
| `crates/core` | `mot-core` | Agent loop, `AgentEvent` stream, `Provider` and `Tool` traits, `ToolRegistry`, session persistence |
| `crates/providers` | `mot-providers` | Streaming Anthropic client; `CredentialStore` (OS keyring) and the UI-agnostic `AuthFlow` (API key, OAuth PKCE, logout, status) |
| `crates/tools-coding` | `mot-tools-coding` | `read`, `edit`, `write`, `bash`, `grep`, `glob` |
| `crates/tools-web` | `mot-tools-web` | `web_search`, `web_fetch`, delegating to providers |
| `crates/tui` | `mot-tui` | `ratatui` + `crossterm` UI, a pure function of `AgentEvent`s plus input state |
| `crates/cli` | `mot` | Binary: flags, config, headless and interactive modes, login/logout/status |

Dependency rule: `mot-core` depends on no other `mot-*` crate; the provider, tool and UI crates depend on `mot-core` only and never on each other. Only the `mot` crate wires them together. Providers are Cargo features of `mot-providers` (`anthropic`, `openai`, `gemini`, plus `auth`); today only `anthropic` has a client, and the CLI enables it.

</details>

---

## Development

```bash
cargo check --workspace
cargo test --workspace         # deterministic, no network
cargo fmt --all
cargo clippy --workspace --all-targets
```

Commits and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with the crate as scope, e.g. `feat(providers): add Gemini streaming`. PRs are squash-merged into `main`. See [`AGENTS.md`](AGENTS.md) for the design rules.

---

<div align="center">

Released under the [MIT License](LICENSE) · © 2026 Guillem Castro

</div>
