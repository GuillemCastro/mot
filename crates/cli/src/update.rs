//! `mot update`: install the newest release over the running binary.
//!
//! mot never installs anything unprompted and never looks for updates on its
//! own: the only network requests here come from running `mot update`.
//!
//! Releases are the binaries published by `.github/workflows/release.yml`, each
//! with a minisign (Ed25519) signature next to it. The release workflow builds
//! the matching public key into the binary; an update is installed only if its
//! signature verifies against that key and names the asset being installed. A
//! build without a key (anything not built by the release workflow) cannot
//! verify updates and refuses to install them.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use minisign_verify::{PublicKey, Signature};

const REPO: &str = env!("CARGO_PKG_REPOSITORY");
const CURRENT: &str = env!("CARGO_PKG_VERSION");

const CHECK_TIMEOUT: Duration = Duration::from_secs(5);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(300);

const EXE_SUFFIX: &str = if cfg!(windows) { ".exe" } else { "" };

/// Base64 public key (the second line of a minisign `.pub` file) that official
/// release binaries are signed with. Set at build time by the release workflow.
const PUBLIC_KEY: Option<&str> = option_env!("MOT_UPDATE_PUBLIC_KEY");

/// `major.minor.patch`. Pre-release tags do not parse, so they are never offered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Version(u64, u64, u64);

impl Version {
    /// `1.2.3` or `v1.2.3`.
    fn parse(s: &str) -> Option<Self> {
        let mut parts = s.strip_prefix('v').unwrap_or(s).split('.');
        let version = Self(
            component(parts.next()?)?,
            component(parts.next()?)?,
            component(parts.next()?)?,
        );
        parts.next().is_none().then_some(version)
    }
}

impl std::fmt::Display for Version {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.0, self.1, self.2)
    }
}

fn component(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

/// Target triple of the release binary for this platform, if one is published.
fn target() -> Option<&'static str> {
    Some(match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => "x86_64-unknown-linux-gnu",
        ("linux", "aarch64") => "aarch64-unknown-linux-gnu",
        ("macos", "x86_64") => "x86_64-apple-darwin",
        ("macos", "aarch64") => "aarch64-apple-darwin",
        ("windows", "x86_64") => "x86_64-pc-windows-msvc",
        _ => return None,
    })
}

// ---- `mot update` -----------------------------------------------------------

/// `mot update [--check]`: install the newest release over the running binary.
pub async fn run(check_only: bool, out: &mut impl Write) -> Result<()> {
    let current = Version::parse(CURRENT).context("this build has an unexpected version")?;
    // A build that cannot verify updates refuses before it contacts anyone.
    let key = if check_only {
        None
    } else {
        Some(signing_key()?)
    };
    let latest = latest_version(&client(false, CHECK_TIMEOUT)?, REPO).await?;
    if latest <= current {
        writeln!(out, "mot v{current} is up to date.")?;
        return Ok(());
    }
    let Some(key) = key else {
        writeln!(
            out,
            "Update available: v{current} -> v{latest}. Run `mot update` to install it."
        )?;
        return Ok(());
    };
    let target = target().with_context(|| {
        format!("no pre-built binary for this platform; build from source: cargo install --git {REPO} mot")
    })?;
    // Replace the file behind any symlink, not the link itself.
    let exe = std::env::current_exe()
        .and_then(fs::canonicalize)
        .context("cannot locate the running executable")?;
    writeln!(out, "Updating mot v{current} -> v{latest}...")?;
    install_release(REPO, latest, target, &exe, &key).await?;
    writeln!(out, "Updated {} to v{latest}.", exe.display())?;
    Ok(())
}

/// `redirects == false` lets the caller read a `Location` header itself.
fn client(redirects: bool, timeout: Duration) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent(concat!("mot/", env!("CARGO_PKG_VERSION")))
        .redirect(if redirects {
            reqwest::redirect::Policy::default()
        } else {
            reqwest::redirect::Policy::none()
        })
        .timeout(timeout)
        .build()
        .context("cannot build HTTP client")
}

/// Newest release, from where `/releases/latest` redirects to. Unlike the
/// GitHub API this is not rate limited.
async fn latest_version(client: &reqwest::Client, repo: &str) -> Result<Version> {
    let response = client
        .get(format!("{repo}/releases/latest"))
        .send()
        .await
        .with_context(|| format!("cannot reach {repo}"))?;
    if !response.status().is_redirection() {
        bail!(
            "no published release found at {repo}/releases (HTTP {})",
            response.status()
        );
    }
    let location = response
        .headers()
        .get(reqwest::header::LOCATION)
        .and_then(|v| v.to_str().ok())
        .context("the latest-release redirect has no location")?;
    version_from_location(location)
}

/// `…/releases/tag/v1.2.3` -> `1.2.3`.
fn version_from_location(location: &str) -> Result<Version> {
    let tag = location
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or_default();
    Version::parse(tag).with_context(|| format!("unexpected release tag `{tag}`"))
}

/// The key release binaries are verified against; refuses when this build has none.
fn signing_key() -> Result<PublicKey> {
    parse_key(PUBLIC_KEY)
}

fn parse_key(raw: Option<&str>) -> Result<PublicKey> {
    let Some(raw) = raw.filter(|k| !k.trim().is_empty()) else {
        bail!(
            "this build of mot has no update signing key, so it cannot verify updates and will not \
             install them; install an official release instead: {REPO}/releases"
        );
    };
    PublicKey::from_base64(raw.trim())
        .map_err(|e| anyhow::anyhow!("invalid update signing key: {e}"))
}

/// Download, verify and install release `version` over `exe`. Nothing is
/// written unless the signature checks out.
async fn install_release(
    repo: &str,
    version: Version,
    target: &str,
    exe: &Path,
    key: &PublicKey,
) -> Result<()> {
    let asset = format!("mot-v{version}-{target}{EXE_SUFFIX}");
    let url = format!("{repo}/releases/download/v{version}/{asset}");
    let client = client(true, DOWNLOAD_TIMEOUT)?;
    let binary = fetch(&client, &url).await?.bytes().await;
    let binary = binary.with_context(|| format!("download of {url} failed"))?;
    let signature_url = format!("{url}.minisig");
    let signature = fetch(&client, &signature_url).await?.text().await;
    let signature = signature.with_context(|| format!("download of {signature_url} failed"))?;

    verify_signature(key, &binary, &signature, &asset)?;
    let exe = exe.to_owned();
    tokio::task::spawn_blocking(move || replace_exe(&exe, &binary))
        .await
        .context("install task failed")?
}

async fn fetch(client: &reqwest::Client, url: &str) -> Result<reqwest::Response> {
    client
        .get(url)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .with_context(|| format!("cannot download {url}"))
}

/// `signature` is the `.minisig` file. Its signed trusted comment must be the
/// asset's name, which pins the version and platform: a genuine signature for
/// another version or target cannot be replayed here.
fn verify_signature(key: &PublicKey, data: &[u8], signature: &str, asset: &str) -> Result<()> {
    let signature = Signature::decode(signature)
        .map_err(|e| anyhow::anyhow!("malformed signature file: {e}"))?;
    key.verify(data, &signature, false)
        .map_err(|e| anyhow::anyhow!("signature check failed: {e}"))?;
    if signature.trusted_comment() != asset {
        bail!(
            "signature check failed: it is for `{}`, not `{asset}`",
            signature.trusted_comment()
        );
    }
    Ok(())
}

/// Stage the new binary next to `exe`, then swap it in, so a failure leaves the
/// old one untouched.
fn replace_exe(exe: &Path, binary: &[u8]) -> Result<()> {
    let dir = exe.parent().context("the executable has no directory")?;
    let staged = dir.join(format!(".mot.new.{}", std::process::id()));
    let result = stage(&staged, binary).and_then(|()| swap(&staged, exe));
    if result.is_err() {
        let _ = fs::remove_file(&staged);
    }
    result.with_context(|| format!("cannot replace {}", exe.display()))
}

fn stage(path: &Path, binary: &[u8]) -> std::io::Result<()> {
    fs::write(path, binary)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755))?;
    }
    Ok(())
}

/// Renaming over a running executable is fine on Unix.
#[cfg(not(windows))]
fn swap(staged: &Path, exe: &Path) -> std::io::Result<()> {
    fs::rename(staged, exe)
}

/// Windows refuses to overwrite a running executable but allows renaming it.
#[cfg(windows)]
fn swap(staged: &Path, exe: &Path) -> std::io::Result<()> {
    let old = exe.with_extension("exe.old");
    // Left behind by the previous update, which could not delete it while running.
    let _ = fs::remove_file(&old);
    fs::rename(exe, &old)?;
    if let Err(e) = fs::rename(staged, exe) {
        let _ = fs::rename(&old, exe);
        return Err(e);
    }
    let _ = fs::remove_file(&old);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    use super::*;

    fn v(s: &str) -> Version {
        Version::parse(s).unwrap()
    }

    #[test]
    fn versions_compare_numerically_and_reject_non_releases() {
        assert!(v("0.10.0") > v("0.9.9"));
        assert!(v("v1.0.0") > v("0.99.99"));
        assert_eq!(v("v1.2.3"), v("1.2.3"));
        assert_eq!(v("1.2.3").to_string(), "1.2.3");
        for bad in [
            "",
            "1.2",
            "1.2.3.4",
            "1.2.x",
            "1.2.3-rc1",
            "1..3",
            "+1.2.3",
            "latest",
        ] {
            assert_eq!(Version::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn release_tag_is_read_from_the_redirect_location() {
        let tag = |l| version_from_location(l).map(|v| v.to_string());
        assert_eq!(
            tag("https://github.com/o/r/releases/tag/v0.2.0").unwrap(),
            "0.2.0"
        );
        assert_eq!(tag("/o/r/releases/tag/v0.2.0/").unwrap(), "0.2.0");
        assert!(tag("https://github.com/o/r/releases").is_err());
    }

    // Throwaway key pairs made with `rsign`; the secret halves were discarded.
    const KEY: &str = "RWTH/hLk/+MxeBrKtqB0/mxcpXzVw2bhKhJDPC+snP86io1+9EQYecY0";
    const OTHER_KEY: &str = "RWR5ge9f41TtLNpNS/8RQFynH3URtE+QZ8dMLeQzd9MwdlW54tfO5jLQ";
    /// Signed by `KEY`: the bytes `new binary`, trusted comment `ASSET`.
    const ASSET: &str = "mot-v0.3.0-x86_64-unknown-linux-gnu";
    const SIGNATURE: &str = "untrusted comment: signature from rsign secret key\n\
        RUTH/hLk/+MxeA8MNNQaVlbvUfC2L5Clm2SqfJuhMz6IEmGB45h2/qpE6ITMml0Rl9hjKRcTsl+hwR2MrWQmgbAnm343xHnpjgI=\n\
        trusted comment: mot-v0.3.0-x86_64-unknown-linux-gnu\n\
        tcMZkadSM9Sr2cbSrFBm3xgIRUMvcE4j5jQsSmdnZjjP1hN9u6iQI1QY7ngysKARiBEl8DZhSnGwMhujMcmYAQ==\n";

    fn public_key(b64: &str) -> PublicKey {
        PublicKey::from_base64(b64).unwrap()
    }

    #[test]
    fn signature_must_match_the_data_the_key_and_the_asset_name() {
        let key = public_key(KEY);
        verify_signature(&key, b"new binary", SIGNATURE, ASSET).unwrap();

        let fail = |key: &PublicKey, data: &[u8], signature: &str, asset: &str| {
            verify_signature(key, data, signature, asset)
                .unwrap_err()
                .to_string()
        };
        assert!(fail(&key, b"tampered", SIGNATURE, ASSET).contains("signature check failed"));
        assert!(
            fail(&public_key(OTHER_KEY), b"new binary", SIGNATURE, ASSET).contains("different key")
        );
        // A genuine signature must not be replayed as another version or platform.
        let other = "mot-v0.2.0-x86_64-unknown-linux-gnu";
        assert!(fail(&key, b"new binary", SIGNATURE, other).contains(&format!("not `{other}`")));
        for malformed in ["", "garbage"] {
            assert!(fail(&key, b"new binary", malformed, ASSET).contains("malformed"));
        }
    }

    #[test]
    fn a_build_without_a_valid_signing_key_refuses_to_update() {
        for raw in [None, Some(""), Some("  ")] {
            let err = parse_key(raw).unwrap_err().to_string();
            assert!(err.contains("no update signing key"), "{raw:?}: {err}");
        }
        let err = parse_key(Some("not base64!")).unwrap_err().to_string();
        assert!(err.contains("invalid update signing key"), "{err}");
        parse_key(Some(KEY)).unwrap();
    }

    #[test]
    fn replace_swaps_the_binary_and_leaves_no_staging_file() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("mot");
        fs::write(&exe, b"old").unwrap();
        replace_exe(&exe, b"new").unwrap();
        assert_eq!(fs::read(&exe).unwrap(), b"new");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&exe).unwrap().permissions().mode() & 0o111,
                0o111
            );
        }
        let names: Vec<_> = fs::read_dir(dir.path()).unwrap().collect();
        assert_eq!(names.len(), 1);
    }

    #[test]
    fn replace_failure_keeps_the_old_binary() {
        let dir = tempfile::tempdir().unwrap();
        // A directory cannot be renamed over by a file.
        let exe = dir.path().join("mot");
        fs::create_dir(&exe).unwrap();
        let err = replace_exe(&exe, b"new").unwrap_err();
        assert!(format!("{err:#}").contains("cannot replace"), "{err:#}");
        assert!(exe.is_dir());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    enum Reply {
        Redirect(&'static str),
        Body(Vec<u8>),
    }

    /// One-thread HTTP server for `routes`; returns its base URL.
    fn serve(routes: Vec<(String, Reply)>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut request = Vec::new();
                let mut buf = [0u8; 1024];
                while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                    match stream.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => request.extend_from_slice(&buf[..n]),
                    }
                }
                let request = String::from_utf8_lossy(&request);
                let path = request.split_whitespace().nth(1).unwrap_or("/");
                let response = match routes.iter().find(|(p, _)| p == path) {
                    Some((_, Reply::Redirect(to))) => {
                        format!("HTTP/1.1 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .into_bytes()
                    }
                    Some((_, Reply::Body(body))) => {
                        let mut r = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .into_bytes();
                        r.extend_from_slice(body);
                        r
                    }
                    None => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_vec(),
                };
                let _ = stream.write_all(&response);
            }
        });
        base
    }

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    #[test]
    fn latest_version_follows_the_release_redirect_without_downloading_it() {
        let base = serve(vec![(
            "/releases/latest".into(),
            Reply::Redirect("/releases/tag/v0.3.0"),
        )]);
        let got = runtime()
            .block_on(latest_version(
                &client(false, CHECK_TIMEOUT).unwrap(),
                &base,
            ))
            .unwrap();
        assert_eq!(got, v("0.3.0"));
    }

    #[test]
    fn latest_version_errors_when_there_is_no_release() {
        let base = serve(vec![]);
        let err = runtime()
            .block_on(latest_version(
                &client(false, CHECK_TIMEOUT).unwrap(),
                &base,
            ))
            .unwrap_err()
            .to_string();
        assert!(err.contains("no published release"), "{err}");
    }

    /// Server with release `ASSET` (as `binary`) and, optionally, its `.minisig`.
    #[cfg(unix)]
    fn serve_release(binary: &[u8], signature: Option<&str>) -> String {
        let file = format!("/releases/download/v0.3.0/{ASSET}");
        let mut routes = vec![(file.clone(), Reply::Body(binary.to_vec()))];
        if let Some(signature) = signature {
            routes.push((
                format!("{file}.minisig"),
                Reply::Body(signature.as_bytes().to_vec()),
            ));
        }
        serve(routes)
    }

    #[cfg(unix)]
    fn install(base: &str, exe: &Path) -> Result<()> {
        runtime().block_on(install_release(
            base,
            v("0.3.0"),
            "x86_64-unknown-linux-gnu",
            exe,
            &public_key(KEY),
        ))
    }

    #[cfg(unix)]
    #[test]
    fn install_release_downloads_verifies_and_replaces_the_binary() {
        let base = serve_release(b"new binary", Some(SIGNATURE));
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("mot");
        fs::write(&exe, b"old binary").unwrap();
        install(&base, &exe).unwrap();
        assert_eq!(fs::read(&exe).unwrap(), b"new binary");
    }

    #[cfg(unix)]
    #[test]
    fn install_release_without_a_valid_signature_leaves_the_binary_alone() {
        let cases: [(&[u8], Option<&str>, &str); 2] = [
            // Signature is genuine but the binary was swapped.
            (b"tampered", Some(SIGNATURE), "signature check failed"),
            // Release published without a signature.
            (b"new binary", None, ".minisig"),
        ];
        for (binary, signature, expected) in cases {
            let base = serve_release(binary, signature);
            let dir = tempfile::tempdir().unwrap();
            let exe = dir.path().join("mot");
            fs::write(&exe, b"old binary").unwrap();
            let err = format!("{:#}", install(&base, &exe).unwrap_err());
            assert!(err.contains(expected), "{err}");
            assert_eq!(fs::read(&exe).unwrap(), b"old binary");
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        }
    }
}
