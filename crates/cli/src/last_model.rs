//! Best-effort model preference, separate from the user's configuration.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use mot_core::ModelRef;

pub struct LastModel {
    dir: Option<PathBuf>,
    saved: Option<ModelRef>,
}

impl LastModel {
    pub fn load(dir: Option<PathBuf>) -> Self {
        let saved = dir
            .as_ref()
            .and_then(|dir| std::fs::read_to_string(dir.join("last-model")).ok())
            .filter(|text| text.trim().lines().count() == 1)
            .and_then(|text| text.parse().ok());
        Self { dir, saved }
    }

    pub fn get(&self) -> Option<&ModelRef> {
        self.saved.as_ref()
    }

    pub async fn remember(&mut self, model: &ModelRef) -> anyhow::Result<()> {
        let Some(dir) = self.dir.clone().filter(|_| self.get() != Some(model)) else {
            return Ok(());
        };
        let text = model.to_string();
        tokio::task::spawn_blocking(move || save(&dir, &text)).await??;
        self.saved = Some(model.clone());
        Ok(())
    }
}

fn save(dir: &Path, text: &str) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    writeln!(file, "{text}")?;
    // Replace atomically so concurrent CLI runs never leave a partial model id.
    file.persist(dir.join("last-model"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn remembers_and_replaces_model_ids_in_fresh_instances() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = Some(tmp.path().join("mot"));
        let mut state = LastModel::load(dir.clone());
        assert_eq!(state.get(), None);
        assert!(!dir.as_ref().unwrap().exists());
        for model in [
            ModelRef::new("local", "vendor/one"),
            ModelRef::new("work", "two"),
        ] {
            state.remember(&model).await.unwrap();
            assert_eq!(LastModel::load(dir.clone()).get(), Some(&model));
        }
    }

    #[test]
    fn ignores_malformed_state() {
        let dir = tempfile::tempdir().unwrap();
        for text in ["no-provider", "local/", "local/one\nlocal/two"] {
            save(dir.path(), text).unwrap();
            assert_eq!(LastModel::load(Some(dir.path().into())).get(), None);
        }
    }
}
