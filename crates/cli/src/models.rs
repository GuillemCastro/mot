//! `mot models`: print the models the configured providers offer.

use std::io::Write;

use mot_core::ModelInfo;
use mot_providers::anthropic::AnthropicProvider;

use crate::headless::Status;

/// Live listing; if that fails, say why on `err` and show the built-in list.
pub async fn run<O: Write, E: Write>(
    provider: &AnthropicProvider,
    out: &mut O,
    err: &mut E,
) -> Status {
    let models = match provider.fetch_models().await {
        Ok(models) if !models.is_empty() => models,
        Ok(_) => {
            let _ = writeln!(
                err,
                "mot: note: no models returned; showing the built-in list"
            );
            AnthropicProvider::fallback_models()
        }
        Err(e) => {
            let _ = writeln!(
                err,
                "mot: note: live model list unavailable ({e}); showing the built-in list"
            );
            AnthropicProvider::fallback_models()
        }
    };
    match out
        .write_all(render(&models).as_bytes())
        .and_then(|()| out.flush())
    {
        Ok(()) => Status::Ok,
        Err(_) => Status::Failed,
    }
}

/// Left-aligned table with a header row.
fn render(models: &[ModelInfo]) -> String {
    const HEADER: [&str; 5] = ["PROVIDER", "ID", "NAME", "CONTEXT", "MAX OUTPUT"];
    let rows: Vec<[String; 5]> = models
        .iter()
        .map(|m| {
            [
                m.provider.clone(),
                m.id.clone(),
                m.display_name.clone(),
                format_tokens(m.context_window),
                format_tokens(m.max_output_tokens),
            ]
        })
        .collect();

    let mut widths = HEADER.map(str::len);
    for row in &rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }

    let mut out = String::new();
    let mut line = |cells: [&str; 5]| {
        let last = cells.len() - 1;
        for (i, (cell, w)) in cells.iter().zip(widths).enumerate() {
            if i == last {
                out.push_str(cell);
            } else {
                out.push_str(&format!("{cell:<w$}  "));
            }
        }
        out.push('\n');
    };
    line(HEADER);
    for row in &rows {
        line(row.each_ref().map(String::as_str));
    }
    out
}

/// `1000000` -> `1M`, `200000` -> `200K`, unknown -> `-`.
fn format_tokens(n: Option<u32>) -> String {
    match n {
        None => "-".to_string(),
        Some(n) if n >= 1_000_000 && n % 1_000_000 == 0 => format!("{}M", n / 1_000_000),
        Some(n) if n >= 1_000 && n % 1_000 == 0 => format!("{}K", n / 1_000),
        Some(n) => n.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(id: &str, name: &str, ctx: Option<u32>, out: Option<u32>) -> ModelInfo {
        ModelInfo {
            id: id.into(),
            display_name: name.into(),
            provider: "anthropic".into(),
            context_window: ctx,
            max_output_tokens: out,
        }
    }

    #[test]
    fn token_counts_are_abbreviated() {
        assert_eq!(format_tokens(Some(1_000_000)), "1M");
        assert_eq!(format_tokens(Some(200_000)), "200K");
        assert_eq!(format_tokens(Some(64_000)), "64K");
        assert_eq!(format_tokens(Some(1_500_000)), "1500K");
        assert_eq!(format_tokens(Some(8_192)), "8192");
        assert_eq!(format_tokens(None), "-");
    }

    #[test]
    fn table_is_aligned_with_header_and_unknown_limits() {
        let table = render(&[
            model(
                "claude-sonnet-5-5",
                "Claude Sonnet 5.5",
                Some(1_000_000),
                Some(128_000),
            ),
            model("m", "M", None, None),
        ]);
        let expected = "\
PROVIDER   ID                 NAME               CONTEXT  MAX OUTPUT
anthropic  claude-sonnet-5-5  Claude Sonnet 5.5  1M       128K
anthropic  m                  M                  -        -
";
        assert_eq!(table, expected);
    }
}
