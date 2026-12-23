//! Elide stale tool results from the history.
//!
//! Every message in the history is sent again on each request, so a large
//! tool result keeps costing tokens long after the model has used it. Results
//! outside a recent window are replaced by a short placeholder; the
//! `ToolUse`/`ToolResult` pairing the providers require is left intact.
//!
//! Rewriting an old message invalidates the provider's prompt cache from that
//! message on, so nothing happens until enough stale bytes have piled up to
//! pay for it, and then every stale result goes at once.

use crate::message::{ContentBlock, Message, Role};

/// Results shorter than this are not worth replacing: the placeholder is
/// about 80 bytes long.
const MIN_ELIDE_BYTES: usize = 512;

/// When stale tool results are elided. Sizes are bytes of tool output
/// (roughly four bytes per token).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrunePolicy {
    /// The newest results, up to this many bytes, are always kept. Results
    /// the model has not seen yet are kept even beyond it.
    pub protect_bytes: usize,
    /// Elide only when that frees at least this many bytes.
    pub min_savings_bytes: usize,
}

impl Default for PrunePolicy {
    /// Keep the newest ~20k tokens of results; elide once ~20k more are stale.
    fn default() -> Self {
        Self {
            protect_bytes: 80_000,
            min_savings_bytes: 80_000,
        }
    }
}

/// Replace stale tool results in `history` with a placeholder, if the policy
/// says it is worth it. Returns the bytes freed (0 when nothing changed).
///
/// Results after the last assistant message are never elided, whatever their
/// size: the model has not seen them yet. They still count towards the window.
///
/// A result with images is never elided. Elided results stay below
/// `MIN_ELIDE_BYTES`, so repeated calls do not touch them again.
pub fn prune_stale_results(history: &mut [Message], policy: &PrunePolicy) -> usize {
    let unseen_from = history
        .iter()
        .rposition(|m| m.role == Role::Assistant)
        .map_or(0, |last| last + 1);

    // Newest first: results are protected until their total passes the window.
    let mut window = 0usize;
    let mut stale = Vec::new();
    let mut stale_bytes = 0usize;
    for (m, message) in history.iter().enumerate().rev() {
        for (b, block) in message.content.iter().enumerate().rev() {
            let ContentBlock::ToolResult { output, images, .. } = block else {
                continue;
            };
            if m >= unseen_from || window < policy.protect_bytes {
                window += output.len();
            } else if output.len() >= MIN_ELIDE_BYTES && images.is_empty() {
                stale.push((m, b));
                stale_bytes += output.len();
            }
        }
    }
    if stale.is_empty() || stale_bytes < policy.min_savings_bytes {
        return 0;
    }

    let mut freed = 0;
    for (m, b) in stale {
        if let ContentBlock::ToolResult { output, .. } = &mut history[m].content[b] {
            let placeholder = format!(
                "[output elided to save context: {} bytes. Run the tool again if you still need it.]",
                output.len()
            );
            freed += output.len().saturating_sub(placeholder.len());
            *output = placeholder;
        }
    }
    freed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::ImageData;

    fn result(id: &str, bytes: usize) -> ContentBlock {
        ContentBlock::ToolResult {
            tool_use_id: id.into(),
            output: "x".repeat(bytes),
            is_error: false,
            images: Vec::new(),
        }
    }

    /// One tool message per `(id, bytes)`, oldest first, then an assistant
    /// message: the model has seen them all.
    fn history(results: &[(&str, usize)]) -> Vec<Message> {
        results
            .iter()
            .map(|(id, bytes)| Message::new(Role::Tool, vec![result(id, *bytes)]))
            .chain([Message::assistant(Vec::new())])
            .collect()
    }

    fn outputs(history: &[Message]) -> Vec<usize> {
        history
            .iter()
            .flat_map(|m| &m.content)
            .map(|b| match b {
                ContentBlock::ToolResult { output, .. } => output.len(),
                _ => panic!("tool results only"),
            })
            .collect()
    }

    const POLICY: PrunePolicy = PrunePolicy {
        protect_bytes: 1500,
        min_savings_bytes: 1000,
    };

    #[test]
    fn stale_results_are_elided_and_recent_ones_kept() {
        // Newest two (2000 bytes) cover the 1500-byte window.
        let mut h = history(&[("a", 1000), ("b", 1000), ("c", 1000), ("d", 1000)]);
        let freed = prune_stale_results(&mut h, &POLICY);

        let sizes = outputs(&h);
        assert_eq!(&sizes[2..], [1000, 1000]);
        assert!(sizes[..2].iter().all(|&n| n < MIN_ELIDE_BYTES), "{sizes:?}");
        assert!(freed > 1700, "{freed}");
        match &h[0].content[0] {
            ContentBlock::ToolResult {
                tool_use_id,
                output,
                ..
            } => {
                assert_eq!(tool_use_id, "a", "pairing id is preserved");
                assert!(output.contains("1000 bytes"), "{output}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn nothing_happens_until_enough_is_stale() {
        // 600 bytes stale: below the 1000-byte minimum, so the cache is kept.
        let mut h = history(&[("a", 600), ("b", 1000), ("c", 1000)]);
        assert_eq!(prune_stale_results(&mut h, &POLICY), 0);
        assert_eq!(outputs(&h), [600, 1000, 1000]);
    }

    #[test]
    fn a_second_pass_changes_nothing() {
        let mut h = history(&[("a", 1000), ("b", 1000), ("c", 1000), ("d", 1000)]);
        prune_stale_results(&mut h, &POLICY);
        let after = h.clone();
        assert_eq!(prune_stale_results(&mut h, &POLICY), 0);
        assert_eq!(h, after);
    }

    #[test]
    fn small_results_and_results_with_images_are_left_alone() {
        let mut h = history(&[("small", 100), ("big", 5000), ("recent", 2000)]);
        h[1].content[0] = ContentBlock::ToolResult {
            tool_use_id: "big".into(),
            output: "x".repeat(5000),
            is_error: false,
            images: vec![ImageData {
                media_type: "image/png".into(),
                data: "AAAA".into(),
            }],
        };
        assert_eq!(prune_stale_results(&mut h, &POLICY), 0);
        assert_eq!(outputs(&h), [100, 5000, 2000]);
    }

    #[test]
    fn results_the_model_has_not_seen_are_kept_whatever_their_size() {
        // One turn's parallel calls overflow the window on their own.
        let mut h = history(&[("old", 1000)]);
        let batch = (0..4).map(|i| result(&format!("new{i}"), 1000)).collect();
        h.push(Message::new(Role::Tool, batch));
        // A prompt after a cancelled run does not make them seen.
        h.push(Message::user("continue"));
        let sizes = |h: &[Message]| outputs(&h[..h.len() - 1]);

        assert!(prune_stale_results(&mut h, &POLICY) > 0);
        let after = sizes(&h);
        assert!(after[0] < MIN_ELIDE_BYTES, "{after:?}");
        assert_eq!(after[1..], [1000; 4]);

        // Once the model has answered, the usual window applies.
        h.pop();
        h.push(Message::assistant(Vec::new()));
        assert!(prune_stale_results(&mut h, &POLICY) > 0);
        let after = outputs(&h);
        assert!(after[..3].iter().all(|&n| n < MIN_ELIDE_BYTES), "{after:?}");
        assert_eq!(after[3..], [1000, 1000]);
    }

    #[test]
    fn other_blocks_and_messages_are_untouched() {
        let mut h = vec![
            Message::user("go"),
            Message::assistant(vec![ContentBlock::Text { text: "ok".into() }]),
        ];
        h.extend(history(&[
            ("a", 1000),
            ("b", 1000),
            ("c", 1000),
            ("d", 1000),
        ]));
        prune_stale_results(&mut h, &POLICY);
        assert_eq!(h[0], Message::user("go"));
        assert_eq!(h[1].text_content(), "ok");
    }
}
