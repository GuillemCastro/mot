//! Raw-mode setup with guaranteed teardown. The UI is inline: there is no
//! alternate screen to enter or leave.

use std::io::{self, Write};
use std::panic;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};

use crossterm::cursor::Show;
use crossterm::event::{
    DisableBracketedPaste, EnableBracketedPaste, KeyboardEnhancementFlags,
    PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};

/// Whether the terminal is currently in our mode; makes `restore` idempotent
/// so the guard, the panic hook and error paths can all call it.
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Puts the terminal into TUI mode on creation and restores it on drop.
pub struct TerminalGuard;

impl TerminalGuard {
    pub fn enter() -> io::Result<Self> {
        // Windows consoles need virtual-terminal output switched on.
        #[cfg(windows)]
        let _ = crossterm::ansi_support::supports_ansi();
        enable_raw_mode()?;
        let mut out = io::stdout();
        // Mouse reporting stays off on purpose: the terminal's own selection,
        // copy and paste keep working as in any other program.
        if let Err(e) = execute!(out, EnableBracketedPaste) {
            let _ = disable_raw_mode();
            return Err(e);
        }
        // Lets terminals that support it report Shift+Enter distinctly; others
        // ignore the sequence (and Windows rejects it, which is fine).
        let _ = execute!(
            out,
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        );
        ACTIVE.store(true, Ordering::SeqCst);
        install_panic_hook();
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore();
    }
}

/// Undo everything `enter` did. Safe to call more than once.
pub fn restore() {
    if !ACTIVE.swap(false, Ordering::SeqCst) {
        return;
    }
    let mut out = io::stdout();
    let _ = execute!(
        out,
        PopKeyboardEnhancementFlags,
        DisableBracketedPaste,
        Show
    );
    let _ = disable_raw_mode();
}

/// Restore the terminal before the panic message prints, so it is readable
/// and the shell is usable afterwards (also under `panic = "abort"`).
fn install_panic_hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            restore();
            // The cursor may sit inside the live area: start the message on a fresh line.
            let _ = io::stdout().write_all(b"\r\n");
            previous(info);
        }));
    });
}
