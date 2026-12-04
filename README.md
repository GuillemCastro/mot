<div align="center">

<img src="assets/mot.png" alt="mot logo" width="180">

<h1>mot</h1>

<p>A fast coding agent, named after a quirky poodle called Tom<sup>†</sup>.</p>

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

Download the archive for your platform from the [releases page](https://github.com/GuillemCastro/mot/releases), along with its `.sha256` file, and verify the checksum before extracting.

```bash
# Linux / macOS (use `shasum -a 256 -c` if `sha256sum` is missing)
sha256sum -c mot-v0.1.0-x86_64-unknown-linux-gnu.tar.gz.sha256
```

```powershell
# Windows (PowerShell): the two hashes must match
(Get-FileHash mot-v0.1.0-x86_64-pc-windows-msvc.zip).Hash
Get-Content mot-v0.1.0-x86_64-pc-windows-msvc.zip.sha256
```

Then put the `mot` binary somewhere on your `PATH`.

### Option 3: build from source

Requires Rust 1.88 or newer. Pin the build to a release tag.

```bash
# install the `mot` binary
cargo install --git https://github.com/GuillemCastro/mot --tag v0.1.0 --locked mot

# or install from a clone
git clone --branch v0.1.0 https://github.com/GuillemCastro/mot && cd mot
cargo install --path crates/cli --locked
```

### Sign in

```bash
mot login        # Claude Pro/Max (browser OAuth) or an API key, stored in the OS keyring
mot              # opens the terminal UI in the current directory
```

---

## Features

<table>
<tr>
<td width="50%" valign="top">

**⚡ Lean startup**
Single-threaded runtime for `--prompt` with no eager network calls or directory scanning at boot.
</td>
<td width="50%" valign="top">
**🧷 Hash-anchored edits**
`read` and `grep` print `line:hash | content`. `edit` takes `start_anchor`/`end_anchor`, re-verifies them against disk, and on mismatch writes nothing and returns fresh anchors.

</td>
</tr>
<tr>
<td valign="top">

**🖥️ Interactive TUI**
Inline terminal UI with streaming markdown, syntax-highlighted code blocks, collapsible tool and thinking blocks, slash commands with fuzzy autocomplete, model picker, and input history.

</td>
<td valign="top">

**📜 Headless mode**
`mot --prompt "..."` runs one prompt to completion. Streams the reply to stdout while keeping tool calls and token usage on stderr.

</td>
</tr>
<tr>
<td valign="top">

**🛠️ Native coding tools**
`read`, `edit`, `write`, `bash`, `grep`, and `glob` built in-process. `bash` runs in its own process group and is killed whole on timeout or cancel (Unix only).

</td>
<td valign="top">

**🌐 Provider-native web access**
`web_search` and `web_fetch` delegate to the first configured provider that supports them (Anthropic's server-side web tools).

</td>
</tr>
<tr>
<td valign="top">

**🔐 Credentials in the OS keyring**
macOS Keychain, Windows Credential Manager, Linux keyutils/Secret Service. OAuth logins refresh automatically; secrets are redacted from logs and output.

</td>
<td valign="top">

**💾 Resumable sessions**
Every conversation is saved as an append-only JSONL file. Reopen any session with `mot --resume <id>`.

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

### Interactive keys and commands

| Key | Action |
|---|---|
| `Enter` | send |
| `Alt+Enter` / `Shift+Enter` | newline |
| `Up` / `Down` | input history (on first / last line) |
| `Esc` | cancel the running turn |
| `Ctrl+C` | cancel the running turn (never quits) |
| `Ctrl+D` | quit when the input is empty, otherwise delete forward |
| `//text` | send a message that starts with `/` |

The UI is inline: scrolling, text selection and copy/paste are the terminal's own, and finished output stays in its scrollback.

| Command | Description |
|---|---|
| `/model [filter]` | switch the active model |
| `/thinking [level]` | show or set the thinking level (`off`, `low`, `medium`, `high`) |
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
| `--thinking <LEVEL>` | Reasoning effort: `off`, `low`, `medium`, or `high`. Default: `off`. |
| `--resume <SESSION_ID>` | Reopen a session in the interactive UI. Conflicts with `--prompt`. |
| `-V, --version` / `-h, --help` | Version / help. |
| `mot models` | Print provider, id, name, context window and max output for each model. |
| `mot login [provider]` | Sign in. Provider defaults to `anthropic`. Choose browser OAuth (PKCE) or an API key. |
| `mot logout [provider]` | Remove one provider's credentials from the keyring. |
| `mot logout --all` | Remove every provider's credentials. Conflicts with `provider`. |
| `mot auth status` | Show each provider's credential source. Never prints secrets. |

Precedence for model, max turns, and thinking level: command line, then config file, then built-in default.

Exit codes: `0` success, `1` failure, `130` cancelled.

</details>

---

## Configuration

Everything is optional. `mot` reads `$XDG_CONFIG_HOME/mot/config.toml`, else `~/.config/mot/config.toml`. A missing file means defaults, and unknown keys are rejected.

```toml
model = "claude-sonnet-5-5"   # default model
max_turns = 50                # max model requests per run (>= 1)
thinking = "off"              # reasoning effort: off, low, medium, or high

[web]
model = "claude-haiku-5-5"    # model for web_search/web_fetch on the active provider
                              # (default: the session model)

[[web.providers]]             # extra providers, tried after the active one
kind = "anthropic"            # only "anthropic" is supported
model = "claude-sonnet-5-5"   # required
api_key_env = "MY_ANTHROPIC_KEY"   # optional: env var holding this provider's key/token
base_url = "https://proxy.example.com"   # optional
```

### Providers

| Provider | Auth methods |
|---|---|
| `anthropic` | Claude Pro/Max OAuth, API key |

<details>
<summary><b>Environment variables and file locations</b></summary>

<br>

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
| `~/.local/share/mot/sessions/<id>.jsonl` | One session per file |

</details>

<details>
<summary><b>Tool reference</b></summary>

<br>

| Tool | Parameters | Notes |
|---|---|---|
| `read` | `path`, `offset` (1-indexed), `limit` (default 500, max 10000) | Lines as `<line>:<hash> \| <content>` |
| `edit` | `path`, `start_anchor`, `end_anchor`, `replacement` | Anchors are `line:hash`, verified against disk before writing. Empty `replacement` deletes the range |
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
