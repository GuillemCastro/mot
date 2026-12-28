<div align="center">

<img src="assets/mot.png" alt="mot logo" width="180">

<h1>mot</h1>

<p>A fast coding agent, named after a quirky poodle called Tom<sup>†</sup>.</p>

<p>
  <img alt="Rust 1.96+" src="https://img.shields.io/badge/rust-1.96%2B-18181b?style=flat-square&logo=rust&logoColor=white">
  <img alt="Edition 2024" src="https://img.shields.io/badge/edition-2024-27272a?style=flat-square">
  <img alt="Version 0.1.0" src="https://img.shields.io/badge/version-0.1.0-27272a?style=flat-square">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-18181b?style=flat-square">
</p>

<p>
  <a href="#quick-start">Quick Start</a> •
  <a href="#philosophy">Philosophy</a> •
  <a href="#usage">Usage</a> •
  <a href="#configuration">Configuration</a>
</p>

</div>

---

## Quick Start

Pick one way to install `mot`, then sign in and start the interactive UI.

### Option 1: install script

> **Warning:** piping a script into a shell is dangerous. Only do it if you trust the source.

```bash
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/GuillemCastro/mot/main/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/GuillemCastro/mot/main/install.ps1 | iex
```

### Option 2: download the binary (recommended)

Download the binary for your platform from the [releases page](https://github.com/GuillemCastro/mot/releases), along with its `.sha256` file, and verify the checksum before running it.

```bash
# Linux / macOS (use `shasum -a 256 -c` if `sha256sum` is missing)
sha256sum -c mot-v0.1.0-x86_64-unknown-linux-gnu.sha256
```

```powershell
# Windows (PowerShell): the two hashes must match
(Get-FileHash mot-v0.1.0-x86_64-pc-windows-msvc.exe).Hash
Get-Content mot-v0.1.0-x86_64-pc-windows-msvc.exe.sha256
```

Then put the `mot` binary somewhere on your `PATH`.

### Option 3: build from source

Requires Rust 1.96 or newer. Pin the build to a release tag.

```bash
# install the `mot` binary
cargo install --git https://github.com/GuillemCastro/mot --tag v0.1.0 --locked mot

# or install from a clone
git clone --branch v0.1.0 https://github.com/GuillemCastro/mot && cd mot
cargo install --path crates/cli --locked
```

### Sign in

```bash
mot login        # pick or add a provider, then sign in (Claude Pro/Max OAuth or an API key, kept in the OS keyring)
                 # for OpenAI, sign in with a ChatGPT Plus/Pro account or paste an API key
mot              # opens the terminal UI in the current directory
```

---

## Philosophy

- **Zero lag:** No background daemon and no repository indexing. At startup `mot` reads its config and any `AGENTS.md` files, then draws the prompt. Nothing touches the network until you send a request.
- **Zero tracking:** No telemetry or tracking. The only network traffic is requests to the provider you configured, plus whatever tools you or the model invoke. Credentials live in the OS keyring (or env vars) and are redacted from logs and rendered output. The built-in tools (`read`, `edit`, `write`, `bash`, `grep`, `glob`) run in-process.
- **Zero bloat:** One small binary, with no interpreter or runtime to install and no plugin system to manage. The dependency set is kept small on purpose.

---

## Usage

```bash
mot                                  # interactive UI
mot --resume <SESSION_ID>            # reopen a saved session in the UI
mot -p "explain crates/core/src/agent/mod.rs"
mot -p "add a --verbose flag" -m anthropic/claude-sonnet-5-5
mot models                           # list available models
mot auth status                      # where each credential comes from (never prints secrets)
mot update                           # install the latest release over this binary
mot update --check                   # only report whether a newer release exists
mot logout --all                     # remove every stored credential
```

### Interactive keys and commands

| Key | Action |
|---|---|
| `Enter` | send |
| `Alt+Enter` / `Shift+Enter` | newline |
| `Up` / `Down` | input history (on first / last line) |
| `Esc` | close the open overlay, otherwise cancel the running turn |
| `Ctrl+C` | clear the input, then close the open overlay, then cancel the running turn, one per press (never quits) |
| `Ctrl+D` | quit when the input is empty, otherwise delete forward |
| `//text` | send a message that starts with `/` |

The UI is inline: scrolling, text selection and copy/paste are the terminal's own, and finished output stays in its scrollback.

| Command | Description |
|---|---|
| `/model [filter]` | switch the active model (`/switch` also works) |
| `/thinking [level]` | pick or set the thinking level (`off`, `low`, `medium`, `high`, `xhigh`, `max`) |
| `/clear` | clear the conversation and start a new session (`/new` also works) |
| `/compact [focus]` | summarize older messages to free context, with more detail on `focus` if given |
| `/tools` | list the registered tools |
| `/stats` | show TTFT, tokens/s, token counts, cache hit rate and prompt burn by source |
| `/login` | sign in to a provider, or add a new one (same steps as `mot login`) |
| `/logout` | remove a stored credential |
| `/help` | show commands and key bindings |
| `/quit` | exit (`/exit` also works) |

<details>
<summary><b>CLI reference</b></summary>

<br>

| Flag / command | Description |
|---|---|
| `-p, --prompt <TEXT>` | Run non-interactively and stream the reply to stdout. Must be non-empty. |
| `-m, --model <MODEL>` | Model to use, as `<provider>/<model>`. |
| `--thinking <LEVEL>` | Reasoning effort: `off`, `low`, `medium`, `high`, `xhigh`, or `max` (providers clamp to what the model supports). |
| `--resume <SESSION_ID>` | Reopen a session in the interactive UI. Conflicts with `--prompt`. |
| `-V, --version` / `-h, --help` | Version / help. |
| `mot models` | Print provider, id, name, context window and max output for each model. |
| `mot login [provider]` | Sign in to a configured provider. Without a name, pick one (shown with its kind and login state) or add a new one, which is written to `config.toml` once the login succeeds. |
| `mot logout [provider]` | Remove one provider's credentials from the keyring. |
| `mot logout --all` | Remove every provider's credentials. Conflicts with `provider`. |
| `mot auth status` | Show each provider's credential source. Never prints secrets. |

Exit codes: `0` success, `1` failure, `130` cancelled.

</details>

---

## Configuration

Everything is optional. `mot` reads `$XDG_CONFIG_HOME/mot/config.toml`, else `~/.config/mot/config.toml`. On Windows it reads `%APPDATA%\mot\config.toml`. A missing file means defaults, and unknown keys are rejected.

```toml
model = "anthropic/claude-sonnet-5-5"   # default model, as <provider>/<model>
max_parallel_tools = 8        # max tool calls from one response running at once (>= 1)
thinking = "off"              # reasoning effort: off, low, medium, high, xhigh, or max

[compaction]
auto = true                   # summarize older messages when the context is nearly full, or large with an expired prompt cache
# model = "anthropic/claude-haiku-5-5"   # optional: model that writes the summaries (default: the active model)

# Named providers. None exist until you add one: `mot login` creates the entry for you. The name is the <provider>
# in <provider>/<model> and the keyring account, so you can have several accounts.
[providers.work-claude]
kind = "anthropic"                         # "anthropic" or "openai"
base_url = "https://proxy.example.com"     # optional
api_key_env = "WORK_CLAUDE_KEY"            # optional: env var holding this provider's key/token
web_search_model = "claude-haiku-5-5"      # optional: model for web_search/web_fetch
                                           # (default: the session model)

# Optional limits for one model. They win over what the provider reports. A smaller window compacts earlier.
[providers.work-claude.models."claude-opus-5-6"]
context_window = 200000

[providers.openai]
kind = "openai"                            # API key from OPENAI_API_KEY, or a key or ChatGPT sign-in in the keyring
# web_search = false                       # optional: disable OpenAI web search and fetch

# OpenAI-compatible servers (Ollama, vLLM, LM Studio, OpenRouter, ...): kind "openai" plus a base_url.
# `mot login` adds them as "OpenAI-compatible". Models are listed from the server.
[providers.localhost]
kind = "openai"
base_url = "http://localhost:11434/v1"
auth = "none"                              # the server takes no key
```

### Providers

| Provider | Auth methods |
|---|---|
| `anthropic` | Claude Pro/Max OAuth, API key |
| `openai` | ChatGPT Plus/Pro OAuth (browser), API key |
| OpenAI-compatible (`openai` with `base_url`) | API key, or none |

<details>
<summary><b>Environment variables and file locations</b></summary>

<br>

| Variable | Purpose |
|---|---|
| `ANTHROPIC_OAUTH_TOKEN` | Anthropic subscription OAuth token |
| `ANTHROPIC_API_KEY` | Anthropic Console API key |
| `ANTHROPIC_BASE_URL` | Override the API origin for the active provider |
| `OPENAI_API_KEY` | OpenAI API key |
| `XDG_CONFIG_HOME` | Config directory base on Linux and macOS (fallback: `$HOME/.config`) |
| `XDG_DATA_HOME` | Data directory base on Linux and macOS (fallback: `$HOME/.local/share`) |

| Linux and macOS | Windows | Contents |
|---|---|---|
| `~/.config/mot/config.toml` | `%APPDATA%\mot\config.toml` | Optional config |
| `~/.local/share/mot/sessions/<id>.jsonl` | `%APPDATA%\mot\sessions\<id>.jsonl` | One session per file |

</details>

<details>
<summary><b>Tool reference</b></summary>

<br>

| Tool | Parameters | Notes |
|---|---|---|
| `read` | `path`, `offset` (1-indexed), `limit` (default 500, max 10000) | Lines as `<line>:<hash> \| <content>` |
| `edit` | `path`, `anchors`, `replacement`, `insert_after` | Anchors are `line:hash`, verified against disk before writing. Pass one for every line to replace, so a change anywhere in the range is caught. Empty `replacement` deletes the lines |
| `write` | `path`, `content` | Creates or atomically overwrites a file |
| `bash` | `command`, `timeout_secs` (max 3600) | Own process group, stdout and stderr interleaved, Unix only |
| `grep` | `pattern`, `path`, `glob`, `case_sensitive` | In-process regex search, output carries edit-ready anchors |
| `glob` | `pattern`, `path`, `sort` (`modified` \| `name`), `max_results` (default 200) | Honors `.gitignore` |
| `web_search` | `query` | Delegated to a provider with native web search |
| `web_fetch` | `url` | Delegated to a provider with native web fetch |

</details>

---

<div align="center">

Released under the [MIT License](LICENSE) · © 2026 Guillem Castro

</div>
