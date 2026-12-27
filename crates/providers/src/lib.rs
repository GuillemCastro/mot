//! `mot-providers`: streaming SSE clients implementing `mot_core::Provider`,
//! plus the credential store and sign-in flows they share.
//! Each backend is gated behind a Cargo feature (`anthropic`, `openai`, `gemini`).

#[cfg(feature = "auth")]
pub mod credentials;

#[cfg(any(feature = "anthropic", feature = "openai"))]
mod effort;
#[cfg(any(feature = "anthropic", feature = "openai"))]
mod http;
#[cfg(any(feature = "anthropic", feature = "openai"))]
mod overrides;

#[cfg(any(feature = "anthropic", feature = "openai"))]
pub mod loopback;
// The login flow (`auth_flow`) uses all of it only with both features.
#[cfg(any(feature = "anthropic", feature = "openai"))]
#[cfg_attr(not(all(feature = "anthropic", feature = "openai")), allow(dead_code))]
mod oauth;

#[cfg(feature = "anthropic")]
pub mod anthropic;
#[cfg(all(feature = "anthropic", feature = "openai"))]
mod auth_flow;
#[cfg(feature = "openai")]
pub mod openai;

#[cfg(all(test, any(feature = "anthropic", feature = "openai")))]
mod test_http;

#[cfg(feature = "auth")]
pub use credentials::{
    AuthStatus, CredentialKind, CredentialStore, MemoryBackend, OsKeyring, ProviderAuth,
    SecretBackend, StoreError, StoredCredential,
};

#[cfg(all(feature = "anthropic", feature = "openai"))]
pub use auth_flow::{
    AuthFlow, AuthFlowError, ConfiguredProvider, OAuthKind, OAuthStart, PendingOAuth,
};
#[cfg(any(feature = "anthropic", feature = "openai"))]
pub use loopback::{CallbackError, Loopback};
#[cfg(any(feature = "anthropic", feature = "openai"))]
pub use overrides::ModelOverride;
