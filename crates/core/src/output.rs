//! Collects the output of every tool call and applies its size limit.
//!
//! Output over the limit keeps its head and tail. All of it is streamed to a
//! spill file, so the model can still read what was left out and memory use
//! does not grow with the output.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::fs::File;
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;

/// Spill files older than this are deleted when the next one is created.
const SPILL_MAX_AGE: Duration = Duration::from_secs(7 * 24 * 3600);
/// How far from a cut to look for a line boundary to cut at instead.
const LINE_ALIGN_WINDOW: usize = 1024;

/// Where the output of one tool call goes. Tools may write to it while they
/// run; the text they return is added at the end. Clones share the output.
#[derive(Clone)]
pub struct OutputSink(Arc<Mutex<Collector>>);

impl OutputSink {
    /// `limit` is the most bytes [`OutputSink::finish`] returns. Without a
    /// `spill_dir`, whatever is left out is lost.
    pub fn new(limit: usize, tool: &str, spill_dir: Option<PathBuf>) -> Self {
        Self(Arc::new(Mutex::new(Collector {
            limit,
            tool: tool.to_string(),
            spill_dir,
            total: 0,
            head: Vec::new(),
            tail: Vec::new(),
            partial: Vec::new(),
            spill: None,
        })))
    }

    /// Add output. A character may be split across writes. Bytes that are not
    /// UTF-8 are replaced.
    pub async fn write(&self, bytes: &[u8]) {
        self.0.lock().await.write(bytes).await;
    }

    /// Add `text`, on its own line, and return the result for the model.
    pub async fn finish(&self, text: &str) -> String {
        self.0.lock().await.finish(text).await
    }
}

struct Collector {
    limit: usize,
    tool: String,
    /// Taken when the spill file is created.
    spill_dir: Option<PathBuf>,
    total: usize,
    /// The first `limit` bytes.
    head: Vec<u8>,
    /// At least the last `limit` bytes. Everything, while within the limit.
    tail: Vec<u8>,
    /// Start of a character whose other bytes have not arrived.
    partial: Vec<u8>,
    spill: Option<(PathBuf, File)>,
}

impl Collector {
    async fn write(&mut self, bytes: &[u8]) {
        let joined;
        let bytes = if self.partial.is_empty() {
            bytes
        } else {
            let mut all = std::mem::take(&mut self.partial);
            all.extend_from_slice(bytes);
            joined = all;
            &joined
        };
        let (complete, partial) = bytes.split_at(complete_len(bytes));
        self.partial = partial.to_vec();
        self.add(&String::from_utf8_lossy(complete)).await;
    }

    async fn add(&mut self, text: &str) {
        let bytes = text.as_bytes();
        if self.total + bytes.len() > self.limit {
            if let Some(dir) = self.spill_dir.take() {
                self.spill = create_spill(dir, self.tool.clone()).await;
                // Still within the limit until now, so this is everything.
                let so_far = std::mem::take(&mut self.tail);
                self.save(&so_far).await;
                self.tail = so_far;
            }
            self.save(bytes).await;
        }
        self.total += bytes.len();
        let room = self.limit - self.head.len();
        self.head.extend_from_slice(&bytes[..room.min(bytes.len())]);
        self.tail
            .extend_from_slice(&bytes[bytes.len().saturating_sub(self.limit)..]);
        // Trim lazily so the cost stays amortized.
        if self.tail.len() > self.limit.saturating_mul(2) {
            self.tail.drain(..self.tail.len() - self.limit);
        }
    }

    async fn save(&mut self, bytes: &[u8]) {
        if let Some((_, file)) = &mut self.spill
            && file.write_all(bytes).await.is_err()
        {
            self.drop_spill().await;
        }
    }

    /// An incomplete file must not be presented as the full output.
    async fn drop_spill(&mut self) {
        if let Some((path, file)) = self.spill.take() {
            drop(file);
            let _ = tokio::fs::remove_file(path).await;
        }
    }

    async fn finish(&mut self, text: &str) -> String {
        if !self.partial.is_empty() {
            let partial = std::mem::take(&mut self.partial);
            self.add(&String::from_utf8_lossy(&partial)).await;
        }
        if !text.is_empty() {
            if self.tail.last().is_some_and(|&b| b != b'\n') {
                self.add("\n").await;
            }
            self.add(text).await;
        }
        if self.total <= self.limit {
            return String::from_utf8_lossy(&self.tail).into_owned();
        }
        // Writes are buffered, so a full disk may only show up here.
        if let Some((_, file)) = &mut self.spill
            && file.flush().await.is_err()
        {
            self.drop_spill().await;
        }
        self.shorten()
    }

    /// Head, note and tail, `limit` bytes at most.
    fn shorten(&self) -> String {
        let saved = self.spill.as_ref().map(|(path, _)| path.as_path());
        // No real number is larger than the total. One more byte is for the
        // line break before the note.
        let max = self.total;
        let reserved = note(max, saved, (max, max)).len() + 1;
        let half = self.limit.saturating_sub(reserved) / 2;

        let is_boundary = |b: u8| b & 0xC0 != 0x80;
        let mut end = half;
        while end > 0 && !is_boundary(self.head[end]) {
            end -= 1;
        }
        let mut start = self.tail.len() - half;
        while start < self.tail.len() && !is_boundary(self.tail[start]) {
            start += 1;
        }
        // Prefer whole lines when a line break is close.
        let window = end.saturating_sub(LINE_ALIGN_WINDOW);
        if let Some(i) = self.head[window..end].iter().rposition(|&b| b == b'\n') {
            end = window + i + 1;
        }
        let window = (start + LINE_ALIGN_WINDOW).min(self.tail.len());
        if let Some(i) = self.tail[start..window].iter().position(|&b| b == b'\n')
            && start + i + 1 < self.tail.len()
        {
            start += i + 1;
        }

        let head = String::from_utf8_lossy(&self.head[..end]);
        let tail = String::from_utf8_lossy(&self.tail[start..]);
        let omitted = self.total - head.len() - tail.len();
        let mut out = head.to_string();
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&note(omitted, saved, position_after(&head)));
        out.push_str(&tail);
        out
    }
}

/// Length of `bytes` without a character cut off at the end.
fn complete_len(bytes: &[u8]) -> usize {
    (bytes.len().saturating_sub(3)..bytes.len())
        .find(|&i| {
            bytes[i] >= 0xC0
                && std::str::from_utf8(&bytes[i..])
                    .is_err_and(|e| e.valid_up_to() == 0 && e.error_len().is_none())
        })
        .unwrap_or(bytes.len())
}

/// The marker between head and tail. The position is where the omitted text
/// starts in the saved file, as input for `read`.
fn note(omitted: usize, saved: Option<&Path>, (line, column): (usize, usize)) -> String {
    match saved {
        Some(path) => format!(
            "[{omitted} bytes omitted here. Full output: {}. Continue with offset={line} column={column}]\n",
            path.display()
        ),
        None => format!("[{omitted} bytes omitted here]\n"),
    }
}

/// 1-indexed line and byte column of the text that follows `head`.
fn position_after(head: &str) -> (usize, usize) {
    let line = head.bytes().filter(|&b| b == b'\n').count() + 1;
    let column = head.len() - head.rfind('\n').map_or(0, |i| i + 1) + 1;
    (line, column)
}

async fn create_spill(dir: PathBuf, tool: String) -> Option<(PathBuf, File)> {
    let (path, file) = tokio::task::spawn_blocking(move || create_file(&dir, &tool))
        .await
        .ok()?
        .ok()?;
    Some((path, File::from_std(file)))
}

/// Create a fresh private file in `dir`, first deleting stale ones.
fn create_file(dir: &Path, tool: &str) -> std::io::Result<(PathBuf, std::fs::File)> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    std::fs::create_dir_all(dir)?;
    prune(dir);
    // Tool names can come from MCP servers, so keep only safe characters.
    let tool: String = tool
        .chars()
        .take(64)
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let path = dir.join(format!(
        "{tool}-{secs}-{}-{}.log",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let file = options.open(&path)?;
    Ok((path, file))
}

fn prune(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let stale = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > SPILL_MAX_AGE);
        if stale {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn fit(text: &str, limit: usize, tool: &str, dir: Option<&Path>) -> String {
        let sink = OutputSink::new(limit, tool, dir.map(Path::to_path_buf));
        sink.finish(text).await
    }

    #[tokio::test]
    async fn only_text_over_the_limit_is_cut_and_saved() {
        let dir = tempfile::tempdir().unwrap();
        let spill_dir = dir.path().join("spill");
        let exact = "x".repeat(1000);
        assert_eq!(fit(&exact, 1000, "t", Some(&spill_dir)).await, exact);
        assert!(!spill_dir.exists());

        let over = "x".repeat(1001);
        let out = fit(&over, 1000, "mcp__a/../b", Some(&spill_dir)).await;
        assert!(out.len() <= 1000, "{}", out.len());
        let files: Vec<_> = std::fs::read_dir(&spill_dir).unwrap().flatten().collect();
        assert_eq!(files.len(), 1);
        let path = files[0].path();
        assert!(out.contains(&format!(
            "Full output: {}. Continue with offset=1 column=",
            path.display()
        )));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), over);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    #[tokio::test]
    async fn head_and_tail_are_whole_lines_and_the_count_is_exact() {
        let text: String = (0..1000).map(|i| format!("line {i}\n")).collect();
        let out = fit(&text, 2000, "t", None).await;
        assert!(out.len() <= 2000);
        assert!(out.starts_with("line 0\nline 1\n"), "{out}");
        assert!(out.ends_with("line 998\nline 999\n"), "{out}");
        let (mut kept, mut omitted) = (0, 0);
        for line in out.lines() {
            match line.strip_prefix('[') {
                Some(n) => omitted = n.split(' ').next().unwrap().parse().unwrap(),
                None => {
                    assert!(text.contains(&format!("{line}\n")), "{line}");
                    kept += line.len() + 1;
                }
            }
        }
        assert_eq!(kept + omitted, text.len());
    }

    #[tokio::test]
    async fn the_note_points_at_the_first_omitted_byte() {
        let text = format!("one\ntwo {}", "0123456789".repeat(500));
        let dir = tempfile::tempdir().unwrap();
        let out = fit(&text, 4000, "t", Some(dir.path())).await;
        let (head, rest) = out.split_once("\n[").unwrap();
        assert!(text.starts_with(head));
        let column = head.len() - "one\n".len() + 1;
        assert!(
            rest.contains(&format!("Continue with offset=2 column={column}]")),
            "{out}"
        );
    }

    #[tokio::test]
    async fn a_giant_multibyte_line_is_cut_on_character_boundaries() {
        let text = "é".repeat(5000);
        for limit in 1000..1008 {
            let out = fit(&text, limit, "t", None).await;
            assert!(out.len() <= limit);
            assert!(out.starts_with('é') && out.ends_with('é'));
        }
    }

    #[tokio::test]
    async fn streamed_output_is_saved_in_full_with_bounded_memory() {
        let dir = tempfile::tempdir().unwrap();
        let text: String = (0..20_000).map(|i| format!("é€ {i}\n")).collect();
        let sink = OutputSink::new(1000, "t", Some(dir.path().to_path_buf()));
        // Chunks of 7 bytes split characters.
        for chunk in text.as_bytes().chunks(7) {
            sink.write(chunk).await;
            let c = sink.0.lock().await;
            assert!(c.head.len() <= 1000 && c.tail.len() <= 2000);
        }
        let out = sink.finish("[exit code 1]").await;
        assert!(out.len() <= 1000);
        assert!(out.starts_with("é€ 0\n"), "{out}");
        assert!(out.ends_with("é€ 19999\n[exit code 1]"), "{out}");
        let file = std::fs::read_dir(dir.path()).unwrap().next().unwrap();
        let saved = std::fs::read_to_string(file.unwrap().path()).unwrap();
        assert!(saved == format!("{text}[exit code 1]"));
    }

    #[tokio::test]
    async fn short_streamed_output_is_returned_whole_without_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let sink = OutputSink::new(1000, "t", Some(dir.path().to_path_buf()));
        sink.write(b"a\xffb\xc3").await;
        assert_eq!(sink.finish("end").await, "a\u{fffd}b\u{fffd}\nend");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[tokio::test]
    async fn a_failed_save_still_cuts_and_names_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("not-a-dir");
        std::fs::write(&file, "").unwrap();
        let out = fit(&"x".repeat(5000), 1000, "t", Some(&file)).await;
        assert!(out.len() <= 1000);
        assert!(out.contains("bytes omitted here]"), "{out}");
    }

    #[test]
    fn stale_spill_files_are_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let old = dir.path().join("old.log");
        let file = std::fs::File::create(&old).unwrap();
        file.set_modified(SystemTime::now() - SPILL_MAX_AGE - Duration::from_secs(60))
            .unwrap();
        let (path, _) = create_file(dir.path(), "t").unwrap();
        assert!(path.exists() && !old.exists());
    }
}
