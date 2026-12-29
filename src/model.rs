//! The one model this process serves, loaded at boot (E1).
//!
//! **THE MODEL IS A CHART VALUE, NEVER A CODE CONSTANT (ADR-1820).** The chart
//! names it (`model.id`, `family`, `revision`, `digest`), the pod pulls its OCI
//! artifact by digest onto a read-only volume at `EMBED_MODEL_DIR` before this
//! process starts, and boot:
//!
//! 1. reads the eight settings, refusing a bad family or pool size before any
//!    file is read ([`settings`]);
//! 2. reads every file the loader uses and recomputes the manifest digest,
//!    refusing a mismatch naming the directory and both digests ([`files`]);
//! 3. checks `config.json`'s `model_type` against the family, so a model is
//!    never fed to the wrong adapter;
//! 4. reads the pooling module, whose width is the vector's dimension;
//! 5. builds the tokenizer and the family's encoder ([`adapter`]).
//!
//! The model is on a local volume when the process starts, so it is not a lazy
//! dependency: every failure here refuses the boot.

mod adapter;
mod files;
mod settings;

use std::path::PathBuf;

use serde_json::Value;

pub use adapter::Encoder;
pub use files::{ModelFiles, MANIFEST_FILES};
pub use settings::{
    Family, Settings, SettingsError, INFERENCE_BATCH_SIZE, INFERENCE_CONCURRENCY,
    INFERENCE_THREADS, MAX_BATCH_SIZE, MODEL_DIR, MODEL_FAMILY, MODEL_ID, MODEL_REVISION,
    MODEL_SHA256, VARIABLES,
};

/// What boot knows about the loaded model: what the boot log names and what
/// an `Embed` response reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    pub family: Family,
    pub revision: String,
    /// The manifest digest, lowercase hex.
    pub digest: String,
    /// The length of every vector this model produces.
    pub dimension: usize,
}

/// How token vectors become one text vector, as `1_Pooling/config.json`
/// states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    Mean,
    Cls,
}

/// A loaded model: its description, its tokenizer, its encoder and its
/// pooling.
#[derive(Debug)]
pub struct Model {
    info: ModelInfo,
    tokenizer: tokenizers::Tokenizer,
    encoder: Encoder,
    pooling: Pooling,
}

impl Model {
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn tokenizer(&self) -> &tokenizers::Tokenizer {
        &self.tokenizer
    }

    pub fn encoder(&self) -> &Encoder {
        &self.encoder
    }

    pub fn pooling(&self) -> Pooling {
        self.pooling
    }
}

/// Why the model was refused. Each names the path or the values involved.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(
        "{MODEL_DIR}={} cannot be used: {reason}. The pod mounts the model artifact there \
         before embed starts (ADR-1820); without it there is nothing to serve.",
        dir.display()
    )]
    Directory { dir: PathBuf, reason: String },
    #[error("the model file {} cannot be read: {reason}", path.display())]
    File { path: PathBuf, reason: String },
    #[error(
        "the model in {} has manifest digest {actual}, but {MODEL_SHA256} states {stated}. \
         Refusing to serve a model other than the one the chart names in `model.digest` \
         (ADR-1658, ADR-1820)",
        dir.display()
    )]
    Digest {
        dir: PathBuf,
        stated: String,
        actual: String,
    },
    #[error(
        "{MODEL_FAMILY}={family}, but {}/config.json states model_type {model_type}: the \
         model in that directory is not a {family} model. Set `model.family` to the \
         model's family (bert or modernbert)",
        dir.display()
    )]
    Family {
        dir: PathBuf,
        family: Family,
        model_type: String,
    },
    #[error("the model file {} is refused: {reason}", path.display())]
    Invalid { path: PathBuf, reason: String },
}

/// Load the model `settings` names.
pub fn load(settings: &Settings) -> Result<Model, LoadError> {
    let mut files = ModelFiles::read(&settings.dir)?;
    let actual = files.digest();
    if actual != settings.sha256 {
        return Err(LoadError::Digest {
            dir: settings.dir.clone(),
            stated: settings.sha256.clone(),
            actual,
        });
    }

    let config = json(&files, "config.json")?;
    let model_type = config.get("model_type").and_then(Value::as_str);
    if model_type != Some(settings.family.as_str()) {
        return Err(LoadError::Family {
            dir: settings.dir.clone(),
            family: settings.family,
            model_type: model_type.map_or_else(|| "(none)".to_string(), |t| format!("{t:?}")),
        });
    }
    let (pooling, dimension) = pooling(&files, &config)?;

    let tokenizer =
        tokenizers::Tokenizer::from_bytes(files.get("tokenizer.json")).map_err(|e| {
            LoadError::Invalid {
                path: files.path("tokenizer.json"),
                reason: e.to_string(),
            }
        })?;
    let weights = files.take("model.safetensors");
    let encoder =
        adapter::load(settings.family, config, weights).map_err(|reason| LoadError::Invalid {
            path: files.dir().join("model.safetensors"),
            reason,
        })?;

    Ok(Model {
        info: ModelInfo {
            id: settings.id.clone(),
            family: settings.family,
            revision: settings.revision.clone(),
            digest: actual,
            dimension,
        },
        tokenizer,
        encoder,
        pooling,
    })
}

/// A manifest file parsed as JSON.
fn json(files: &ModelFiles, name: &str) -> Result<Value, LoadError> {
    serde_json::from_slice(files.get(name)).map_err(|e| LoadError::Invalid {
        path: files.path(name),
        reason: format!("not JSON: {e}"),
    })
}

/// The pooling the model's files name, and the vector width: the pooling
/// module's `word_embedding_dimension`, which must equal the encoder's
/// `hidden_size`.
fn pooling(files: &ModelFiles, config: &Value) -> Result<(Pooling, usize), LoadError> {
    const POOLING: &str = "1_Pooling/config.json";
    let invalid = |reason: String| LoadError::Invalid {
        path: files.path(POOLING),
        reason,
    };
    let module = json(files, POOLING)?;
    let flag = |key: &str| module.get(key).and_then(Value::as_bool) == Some(true);
    let modes = [
        "pooling_mode_mean_tokens",
        "pooling_mode_cls_token",
        "pooling_mode_max_tokens",
        "pooling_mode_mean_sqrt_len_tokens",
    ];
    let on: Vec<&str> = modes.into_iter().filter(|m| flag(m)).collect();
    let pooling = match on.as_slice() {
        ["pooling_mode_mean_tokens"] => Pooling::Mean,
        ["pooling_mode_cls_token"] => Pooling::Cls,
        other => {
            return Err(invalid(format!(
                "it turns on {other:?}; this build pools by exactly one of \
                 pooling_mode_mean_tokens or pooling_mode_cls_token"
            )))
        }
    };
    let width = module
        .get("word_embedding_dimension")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("it states no word_embedding_dimension".to_string()))?;
    let hidden = config.get("hidden_size").and_then(Value::as_u64);
    if hidden != Some(width) {
        return Err(invalid(format!(
            "its word_embedding_dimension {width} is not config.json's hidden_size {hidden:?}"
        )));
    }
    let dimension = usize::try_from(width)
        .map_err(|_| invalid(format!("word_embedding_dimension {width} is too large")))?;
    Ok((pooling, dimension))
}
