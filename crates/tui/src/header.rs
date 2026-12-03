//! The startup header: a small poodle face on the left, the name and version,
//! the model and the working location on the right.
//!
//! The face is a 9x6 pixel grid drawn two pixels per terminal cell with half
//! blocks, so it is three rows tall and needs no image at runtime.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use crate::markdown::dim;

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// `.` transparent, `E` ears, `F` face, `o` eyes, `N` nose.
const FACE: [&str; 6] = [
    "...FFF...",
    ".FFFFFFF.",
    "EEFoFoFEE",
    "EEFFFFFEE",
    "EEEFNFEEE",
    ".EE.F.EE.",
];
const FACE_ROWS: usize = FACE.len() / 2;
const GAP: &str = "  ";

fn color(px: u8) -> Option<Color> {
    Some(match px {
        b'E' => Color::Rgb(206, 155, 104),
        b'F' => Color::Rgb(239, 183, 125),
        b'o' => Color::Rgb(60, 40, 35),
        b'N' => Color::Rgb(80, 52, 44),
        _ => return None,
    })
}

/// The stacked pair of pixels in each cell of face row `row`.
fn face_line(row: usize) -> Vec<Span<'static>> {
    let (top, bottom) = (FACE[2 * row].bytes(), FACE[2 * row + 1].bytes());
    top.zip(bottom)
        .map(|(t, b)| match (color(t), color(b)) {
            (None, None) => Span::raw(" "),
            (Some(t), None) => Span::styled("▀", Style::new().fg(t)),
            (None, Some(b)) => Span::styled("▄", Style::new().fg(b)),
            (Some(t), Some(b)) if t == b => Span::styled("█", Style::new().fg(t)),
            (Some(t), Some(b)) => Span::styled("▀", Style::new().fg(t).bg(b)),
        })
        .collect()
}

/// One-line header, for terminals too short for the full one.
pub fn compact() -> Line<'static> {
    Line::from(title())
}

fn title() -> Vec<Span<'static>> {
    vec![
        Span::styled("mot", Style::new().add_modifier(Modifier::BOLD)),
        Span::styled(format!(" v{VERSION}"), dim()),
    ]
}

/// Face on the left; name and version, `model` and `location` on the right.
pub fn lines(model: &str, location: &str) -> Vec<Line<'static>> {
    let right: [Vec<Span<'static>>; FACE_ROWS] = [
        title(),
        vec![Span::raw(model.to_string())],
        vec![Span::styled(location.to_string(), dim())],
    ];
    right
        .into_iter()
        .enumerate()
        .map(|(row, text)| {
            let mut spans = face_line(row);
            spans.push(Span::raw(GAP));
            spans.extend(text);
            Line::from(spans)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use unicode_width::UnicodeWidthStr;

    fn text(lines: &[Line<'_>]) -> Vec<String> {
        lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect()
    }

    #[test]
    fn face_on_the_left_then_name_version_model_and_location() {
        let rows = text(&lines("claude-sonnet-5-5", "mot (main)"));
        assert_eq!(rows.len(), FACE_ROWS);
        let face_w = FACE[0].len();
        let tails: Vec<&str> = rows
            .iter()
            .map(|r| {
                let at = r.char_indices().nth(face_w + GAP.len()).unwrap().0;
                &r[at..]
            })
            .collect();
        assert_eq!(
            tails,
            [
                format!("mot v{VERSION}").as_str(),
                "claude-sonnet-5-5",
                "mot (main)"
            ]
        );
        assert!(
            rows.iter()
                .all(|r| r.starts_with(|c: char| "▀▄█ ".contains(c)))
        );
    }

    #[test]
    fn every_face_row_is_as_wide_as_the_grid() {
        for row in 0..FACE_ROWS {
            let w: usize = face_line(row).iter().map(|s| s.content.width()).sum();
            assert_eq!(w, FACE[0].len());
        }
    }

    #[test]
    fn eyes_and_nose_are_drawn_over_the_face_colour() {
        let eyes = face_line(1);
        assert_eq!(eyes[3].content, "▀");
        assert_eq!(eyes[3].style.fg, color(b'o'));
        assert_eq!(eyes[3].style.bg, color(b'F'));
    }
}
