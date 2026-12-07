//! Run manifests, target harness definitions, and reproducibility metadata.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

/// Known harness kinds with built-in CLI invocation templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HarnessKind {
    Mot,
    Claude,
    Pi,
    Omp,
    Agy,
    Custom,
}

impl HarnessKind {
    pub fn infer(name: &str, bin: &str) -> Self {
        let lower = format!(
            "{} {}",
            name.to_ascii_lowercase(),
            Path::new(bin)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase()
        );
        if lower.contains("mot") {
            Self::Mot
        } else if lower.contains("claude") {
            Self::Claude
        } else if lower
            .split(|c: char| !c.is_alphanumeric())
            .any(|t| t == "pi")
        {
            Self::Pi
        } else if lower.contains("omp") {
            Self::Omp
        } else if lower.contains("agy") {
            Self::Agy
        } else {
            Self::Custom
        }
    }

    pub fn harbor_agent_import(&self) -> Option<&'static str> {
        match self {
            Self::Mot => Some("mot_bench_agents.mot_agent:MotAgent"),
            Self::Claude => Some("mot_bench_agents.claude_agent:ClaudeAgent"),
            Self::Pi => Some("mot_bench_agents.pi_agent:PiAgent"),
            Self::Omp => Some("mot_bench_agents.omp_agent:OmpAgent"),
            Self::Agy => Some("mot_bench_agents.agy_agent:AgyAgent"),
            Self::Custom => None,
        }
    }
}

/// A single harness target to benchmark (e.g. `mot=./target/release/mot` or `claude=claude`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetSpec {
    pub name: String,
    pub binary: String,
    pub kind: HarnessKind,
    #[serde(default = "default_version_args")]
    pub version_args: Vec<String>,
    /// Optional custom headless args template using `{prompt}` and `{model}` placeholders.
    #[serde(default)]
    pub headless_args: Option<Vec<String>>,
    /// Env var used to redirect Anthropic API requests to our mock server / recording proxy.
    #[serde(default = "default_base_url_env")]
    pub base_url_env: String,
}

fn default_version_args() -> Vec<String> {
    vec!["--version".to_string()]
}

fn default_base_url_env() -> String {
    "ANTHROPIC_BASE_URL".to_string()
}

impl TargetSpec {
    /// Parse `NAME=BINARY` or `BINARY` (derives `NAME` from binary filename).
    pub fn parse(raw: &str) -> Result<Self> {
        let (name, binary) = match raw.split_once('=') {
            Some((n, b)) if !n.trim().is_empty() && !b.trim().is_empty() => {
                (n.trim().to_string(), b.trim().to_string())
            }
            Some(_) => bail!("invalid target spec `{raw}`: expected NAME=BINARY"),
            None => {
                let b = raw.trim();
                if b.is_empty() {
                    bail!("empty target spec");
                }
                let n = Path::new(b)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(b)
                    .to_string();
                (n, b.to_string())
            }
        };
        let kind = HarnessKind::infer(&name, &binary);
        Ok(Self {
            name,
            binary,
            kind,
            version_args: default_version_args(),
            headless_args: None,
            base_url_env: default_base_url_env(),
        })
    }

    /// Build the CLI argument list for a single non-interactive headless prompt.
    pub fn build_headless_args(&self, prompt: &str, model: &str) -> Vec<String> {
        if let Some(ref tpl) = self.headless_args {
            return tpl
                .iter()
                .map(|arg| arg.replace("{prompt}", prompt).replace("{model}", model))
                .collect();
        }
        match self.kind {
            HarnessKind::Mot => vec![
                "--prompt".into(),
                prompt.into(),
                "--model".into(),
                model.into(),
                "--max-turns".into(),
                "1".into(),
            ],
            HarnessKind::Claude => vec![
                "-p".into(),
                prompt.into(),
                "--model".into(),
                model.into(),
                "--max-turns".into(),
                "1".into(),
            ],
            HarnessKind::Pi => vec![
                "-p".into(),
                prompt.into(),
                "--provider".into(),
                "anthropic".into(),
                "--model".into(),
                model.into(),
                "--no-session".into(),
            ],
            HarnessKind::Omp => vec!["-p".into(), prompt.into(), "--model".into(), model.into()],
            HarnessKind::Agy => vec!["-p".into(), prompt.into(), "--model".into(), model.into()],
            HarnessKind::Custom => vec!["--prompt".into(), prompt.into()],
        }
    }

    /// Resolve compiled binary size on disk (follows symlinks via `std::fs::metadata`).
    /// Returns `None` for `#!` script shims (e.g. Node/Python entrypoints) so their tiny
    /// launcher script size is not misreported as a standalone binary size.
    pub fn binary_size_bytes(&self) -> Option<u64> {
        let path = resolve_in_path(&self.binary)?;
        if is_shebang_script(&path) {
            return None;
        }
        std::fs::metadata(path).ok().map(|m| m.len())
    }

    /// Returns `true` if the resolved executable is a `#!` script wrapper.
    pub fn is_script_binary(&self) -> bool {
        resolve_in_path(&self.binary)
            .map(|p| is_shebang_script(&p))
            .unwrap_or(false)
    }

    /// Capture `<binary> --version` output for the run manifest.
    pub fn probe_version(&self) -> Option<String> {
        let out = Command::new(&self.binary)
            .args(&self.version_args)
            .output()
            .ok()?;
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !stdout.is_empty() {
            return Some(stdout);
        }
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        if !stderr.is_empty() {
            Some(stderr)
        } else {
            None
        }
    }
}

pub fn resolve_in_path(binary: &str) -> Option<PathBuf> {
    let p = Path::new(binary);
    if p.components().count() > 1 {
        return p.exists().then(|| p.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn is_shebang_script(path: &Path) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 2];
    f.read_exact(&mut magic).is_ok() && magic == *b"#!"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostInfo {
    pub os: String,
    pub arch: String,
    pub cpu_count: usize,
    pub kernel: Option<String>,
}

impl HostInfo {
    pub fn collect() -> Self {
        let kernel = Command::new("uname")
            .arg("-r")
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty());
        let cpu_count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu_count,
            kernel,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitInfo {
    pub sha: String,
    pub dirty: bool,
    pub branch: Option<String>,
}

impl GitInfo {
    pub fn collect(dir: &Path) -> Option<Self> {
        let sha = Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(dir)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())?;
        let dirty = Command::new("git")
            .args(["status", "--porcelain"])
            .current_dir(dir)
            .output()
            .ok()
            .map(|o| !o.stdout.is_empty())
            .unwrap_or(false);
        let branch = Command::new("git")
            .args(["rev-parse", "--abbrev-ref", "HEAD"])
            .current_dir(dir)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
        Some(Self { sha, dirty, branch })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetManifest {
    pub name: String,
    pub binary: String,
    pub kind: HarnessKind,
    pub version: Option<String>,
    pub binary_size_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunManifest {
    pub run_id: String,
    pub created_unix_ms: u64,
    pub model: Option<String>,
    pub dataset: Option<String>,
    pub trials: u32,
    pub targets: Vec<TargetManifest>,
    pub host: HostInfo,
    pub git: Option<GitInfo>,
}

impl RunManifest {
    pub fn new(
        run_id: String,
        model: Option<String>,
        dataset: Option<String>,
        trials: u32,
        targets: &[TargetSpec],
        repo_dir: &Path,
    ) -> Self {
        let created_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0);
        let target_manifests = targets
            .iter()
            .map(|t| TargetManifest {
                name: t.name.clone(),
                binary: t.binary.clone(),
                kind: t.kind,
                version: t.probe_version(),
                binary_size_bytes: t.binary_size_bytes(),
            })
            .collect();
        Self {
            run_id,
            created_unix_ms,
            model,
            dataset,
            trials,
            targets: target_manifests,
            host: HostInfo::collect(),
            git: GitInfo::collect(repo_dir),
        }
    }

    pub fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("cannot create run directory {}", dir.display()))?;
        let path = dir.join("manifest.json");
        let data = serde_json::to_string_pretty(self)?;
        std::fs::write(&path, data).with_context(|| format!("cannot write {}", path.display()))?;
        Ok(())
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("manifest.json");
        let data = std::fs::read_to_string(&path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        Ok(serde_json::from_str(&data)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_named_and_unnamed_targets() {
        let t1 = TargetSpec::parse("baseline=./target/release/mot").unwrap();
        assert_eq!(t1.name, "baseline");
        assert_eq!(t1.binary, "./target/release/mot");
        assert_eq!(t1.kind, HarnessKind::Mot);

        let t2 = TargetSpec::parse("claude").unwrap();
        assert_eq!(t2.name, "claude");
        assert_eq!(t2.kind, HarnessKind::Claude);
    }
}
