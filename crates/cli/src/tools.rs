//! The tool set the agent runs with: coding tools plus the web tools.

use std::sync::Arc;

use anyhow::{Result, bail};
use mot_core::{Provider, ToolRegistry};
use mot_providers::CredentialStore;
use mot_providers::anthropic::{AnthropicProvider, Credentials};
use std::path::PathBuf;

use mot_tools_coding::{CodingConfig, register_coding_tools_with};
use mot_tools_web::{WebProvider, register_web_tools};

use crate::config::{WebConfig, data_dir};

pub fn build_registry(
    active: Arc<dyn Provider>,
    session_model: &str,
    web: &WebConfig,
    read_roots: Vec<PathBuf>,
) -> Result<ToolRegistry> {
    let mut registry = ToolRegistry::new();
    // `bash` saves oversized output here; `read` and `grep` may open it.
    let spill_dir = data_dir().map(|d| d.join("spill"));
    let mut read_roots = read_roots;
    read_roots.extend(spill_dir.clone());
    register_coding_tools_with(
        &mut registry,
        CodingConfig {
            read_roots,
            bash_spill_dir: spill_dir,
            ..CodingConfig::default()
        },
    );
    let providers = web_providers(active, session_model, web, &|k| std::env::var(k).ok())?;
    register_web_tools(&mut registry, providers);
    Ok(registry)
}

/// Providers for the web tools, in priority order: the active provider first
/// (using `[web] model`, else the session model), then each `[[web.providers]]`.
fn web_providers(
    active: Arc<dyn Provider>,
    session_model: &str,
    web: &WebConfig,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Vec<WebProvider>> {
    let model = web
        .model
        .clone()
        .unwrap_or_else(|| session_model.to_string());
    let mut providers = vec![(active, model)];
    for (i, entry) in web.providers.iter().enumerate() {
        let n = i + 1;
        let provider: Arc<dyn Provider> = match entry.kind.as_str() {
            "anthropic" => {
                let mut p = match &entry.api_key_env {
                    Some(var) => match env(var)
                        .map(|v| v.trim().to_string())
                        .filter(|v| !v.is_empty())
                    {
                        Some(token) => AnthropicProvider::new(Credentials::from_token(token)),
                        None => bail!(
                            "web.providers #{n}: environment variable {var} is not set or empty"
                        ),
                    },
                    // Same lookup as the active provider: env, keyring.
                    None => AnthropicProvider::from_store(CredentialStore::os()),
                };
                if let Some(url) = &entry.base_url {
                    p = p.with_base_url(url);
                }
                Arc::new(p)
            }
            other => {
                bail!("web.providers #{n}: unsupported kind {other:?} (supported: \"anthropic\")")
            }
        };
        providers.push((provider, entry.model.clone()));
    }
    Ok(providers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::WebProviderConfig;

    fn active() -> Arc<dyn Provider> {
        Arc::new(AnthropicProvider::new(Credentials::ApiKey("k".into())))
    }

    fn entry(kind: &str, model: &str, env: Option<&str>) -> WebProviderConfig {
        WebProviderConfig {
            kind: kind.into(),
            model: model.into(),
            api_key_env: env.map(str::to_string),
            base_url: None,
        }
    }

    fn env(vars: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |k| {
            vars.iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        }
    }

    fn models(p: &[WebProvider]) -> Vec<&str> {
        p.iter().map(|(_, m)| m.as_str()).collect()
    }

    #[test]
    fn the_active_provider_comes_first_with_the_session_model_by_default() {
        let p = web_providers(active(), "session-model", &WebConfig::default(), &env(&[])).unwrap();
        assert_eq!(models(&p), ["session-model"]);
        assert!(p[0].0.supports_web_search() && p[0].0.supports_web_fetch());
    }

    #[test]
    fn web_model_overrides_the_session_model_for_the_active_provider() {
        let web = WebConfig {
            model: Some("cheap-model".into()),
            providers: Vec::new(),
        };
        let p = web_providers(active(), "session-model", &web, &env(&[])).unwrap();
        assert_eq!(models(&p), ["cheap-model"]);
    }

    #[test]
    fn extra_providers_follow_in_configured_order_using_their_own_credentials() {
        let web = WebConfig {
            model: None,
            providers: vec![
                entry("anthropic", "second", Some("KEY_A")),
                entry("anthropic", "third", Some("KEY_B")),
            ],
        };
        let p = web_providers(
            active(),
            "first",
            &web,
            &env(&[("KEY_A", "sk-ant-api03-a"), ("KEY_B", "sk-ant-oat01-b")]),
        )
        .unwrap();
        assert_eq!(models(&p), ["first", "second", "third"]);
        assert!(p.iter().all(|(prov, _)| prov.name() == "anthropic"));
    }

    #[test]
    fn missing_key_variables_and_unknown_kinds_are_configuration_errors() {
        let web = WebConfig {
            model: None,
            providers: vec![entry("anthropic", "m", Some("NOPE"))],
        };
        let err = web_providers(active(), "m", &web, &env(&[]))
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("web.providers #1") && err.contains("NOPE"),
            "{err}"
        );

        // Blank counts as unset.
        let err = web_providers(active(), "m", &web, &env(&[("NOPE", "  ")]))
            .err()
            .unwrap();
        assert!(err.to_string().contains("NOPE"));

        let web = WebConfig {
            model: None,
            providers: vec![
                entry("anthropic", "ok", Some("K")),
                entry("gemini", "m", None),
            ],
        };
        let err = web_providers(active(), "m", &web, &env(&[("K", "x")]))
            .err()
            .unwrap();
        let msg = err.to_string();
        assert!(
            msg.contains("#2") && msg.contains("unsupported kind \"gemini\""),
            "{msg}"
        );
    }

    #[test]
    fn the_registry_has_coding_and_web_tools() {
        let registry = build_registry(active(), "m", &WebConfig::default(), Vec::new()).unwrap();
        let names: Vec<String> = registry.specs().into_iter().map(|s| s.name).collect();
        assert_eq!(
            names,
            [
                "bash",
                "edit",
                "glob",
                "grep",
                "read",
                "web_fetch",
                "web_search",
                "write"
            ]
        );
    }
}
