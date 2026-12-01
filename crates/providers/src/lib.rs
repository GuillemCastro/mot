//! `mot-providers`: streaming SSE clients implementing `mot_core::Provider`.
//! Each backend is gated behind a Cargo feature (`anthropic`, `openai`, `gemini`).

#[cfg(feature = "anthropic")]
pub mod anthropic;
