//! Internal, best-effort runtime state. This is not user configuration.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use mot_core::ModelRef;
use serde_json::{Map, Value};

const FILE_NAME: &str = "state.json";
const LAST_MODEL: &str = "last_model";

pub struct RuntimeState {
    dir: Option<PathBuf>,
    last_model: Option<ModelRef>,
}

impl RuntimeState {
    pub fn load(dir: Option<PathBuf>) -> Self {
        let last_model = dir
            .as_deref()
            .and_then(|dir| load_fields(dir).remove(LAST_MODEL))
            .and_then(|value| value.as_str()?.parse().ok());
        Self { dir, last_model }
    }

    pub fn last_model(&self) -> Option<&ModelRef> {
        self.last_model.as_ref()
    }

    pub async fn remember_model(&mut self, model: &ModelRef) -> anyhow::Result<()> {
        let Some(dir) = self
            .dir
            .clone()
            .filter(|_| self.last_model() != Some(model))
        else {
            return Ok(());
        };
        let model_id = model.to_string();
        tokio::task::spawn_blocking(move || {
            let mut fields = load_fields(&dir);
            fields.insert(LAST_MODEL.into(), Value::String(model_id));
            save_fields(&dir, &fields)
        })
        .await??;
        self.last_model = Some(model.clone());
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
            state.remember_model(&model).await.unwrap();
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
            .remember_model(&ModelRef::new("local", "model"))
            .await
            .unwrap();
        assert_eq!(load_fields(dir.path()).get("other"), Some(&extra));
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
