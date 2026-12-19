//! Internal, best-effort runtime state. This is not user configuration.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use mot_core::{ModelRef, ThinkingLevel};
use serde_json::{Map, Value};

const FILE_NAME: &str = "state.json";
const LAST_MODEL: &str = "last_model";
const THINKING: &str = "thinking";

pub struct RuntimeState {
    dir: Option<PathBuf>,
    last_model: Option<ModelRef>,
    thinking: Option<ThinkingLevel>,
}

impl RuntimeState {
    pub fn load(dir: Option<PathBuf>) -> Self {
        let fields = dir.as_deref().map(load_fields).unwrap_or_default();
        let get = |key| fields.get(key).and_then(Value::as_str);
        Self {
            dir,
            last_model: get(LAST_MODEL).and_then(|value| value.parse().ok()),
            thinking: get(THINKING).and_then(|value| value.parse().ok()),
        }
    }

    pub fn last_model(&self) -> Option<&ModelRef> {
        self.last_model.as_ref()
    }

    pub fn thinking(&self) -> Option<ThinkingLevel> {
        self.thinking
    }

    pub async fn remember(
        &mut self,
        model: Option<&ModelRef>,
        thinking: Option<ThinkingLevel>,
    ) -> anyhow::Result<()> {
        let model = model.filter(|model| self.last_model() != Some(*model));
        let thinking = thinking.filter(|level| self.thinking() != Some(*level));
        let Some(dir) = self
            .dir
            .clone()
            .filter(|_| model.is_some() || thinking.is_some())
        else {
            return Ok(());
        };
        let model_id = model.map(ToString::to_string);
        tokio::task::spawn_blocking(move || {
            let mut fields = load_fields(&dir);
            if let Some(model_id) = model_id {
                fields.insert(LAST_MODEL.into(), Value::String(model_id));
            }
            if let Some(level) = thinking {
                fields.insert(THINKING.into(), Value::String(level.to_string()));
            }
            save_fields(&dir, &fields)
        })
        .await??;
        if let Some(model) = model {
            self.last_model = Some(model.clone());
        }
        if let Some(level) = thinking {
            self.thinking = Some(level);
        }
        Ok(())
    }
}

fn load_fields(dir: &Path) -> Map<String, Value> {
    std::fs::read(dir.join(FILE_NAME))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

fn save_fields(dir: &Path, fields: &Map<String, Value>) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut file, fields)?;
    file.write_all(b"\n")?;
    // Replace atomically so concurrent CLI runs never leave a partial file.
    file.persist(dir.join(FILE_NAME)).map_err(io::Error::from)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn remembers_and_replaces_model_ids_in_fresh_instances() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("mot");
        let mut state = RuntimeState::load(Some(dir.clone()));
        assert_eq!(state.last_model(), None);
        assert!(!dir.exists());
        for model in [
            ModelRef::new("local", "vendor/one"),
            ModelRef::new("work", "two"),
        ] {
            state.remember(Some(&model), None).await.unwrap();
            assert_eq!(
                RuntimeState::load(Some(dir.clone())).last_model(),
                Some(&model)
            );
        }
    }

    #[tokio::test]
    async fn updating_the_model_preserves_other_runtime_fields() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = RuntimeState::load(Some(dir.path().into()));
        let extra = serde_json::json!({"example": true});
        save_fields(
            dir.path(),
            &Map::from_iter([("other".into(), extra.clone())]),
        )
        .unwrap();
        state
            .remember(Some(&ModelRef::new("local", "model")), None)
            .await
            .unwrap();
        assert_eq!(load_fields(dir.path()).get("other"), Some(&extra));
    }

    #[tokio::test]
    async fn remembers_thinking_including_explicit_off_without_changing_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let path = Some(dir.path().into());
        let mut state = RuntimeState::load(path.clone());
        let model = ModelRef::new("local", "model");
        state.remember(Some(&model), None).await.unwrap();
        assert_eq!(RuntimeState::load(path.clone()).thinking(), None);
        for level in [ThinkingLevel::Medium, ThinkingLevel::Off] {
            state.remember(None, Some(level)).await.unwrap();
            let reopened = RuntimeState::load(path.clone());
            assert_eq!(reopened.thinking(), Some(level));
            assert_eq!(reopened.last_model(), Some(&model));
        }
        std::fs::write(
            dir.path().join(FILE_NAME),
            r#"{"last_model":"local/model","thinking":"bogus"}"#,
        )
        .unwrap();
        let reopened = RuntimeState::load(path);
        assert_eq!(reopened.thinking(), None);
        assert_eq!(reopened.last_model(), Some(&model));
    }

    #[test]
    fn ignores_malformed_state() {
        let dir = tempfile::tempdir().unwrap();
        for text in ["{", r#"{"last_model":false}"#, r#"{"last_model":"local/"}"#] {
            std::fs::write(dir.path().join(FILE_NAME), text).unwrap();
            assert_eq!(
                RuntimeState::load(Some(dir.path().into())).last_model(),
                None
            );
        }
    }
}
