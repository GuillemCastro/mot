//! Best-effort "open this URL in the user's browser".

use std::process::{Command, Stdio};

/// `true` if a launcher ran and succeeded. Callers always print the URL too:
/// a headless box or WSL without a launcher is normal.
pub fn open(url: &str) -> bool {
    let launchers: &[(&str, &[&str])] = if cfg!(target_os = "macos") {
        &[("open", &[])]
    } else if cfg!(windows) {
        &[("rundll32", &["url.dll,FileProtocolHandler"])]
    } else {
        &[("xdg-open", &[]), ("wslview", &[])]
    };
    launchers.iter().any(|(program, args)| {
        Command::new(program)
            .args(*args)
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}
