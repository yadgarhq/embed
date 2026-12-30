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
//! 5. reads the prompts and the sequence limit the model's files state, when
//!    they ship them (E2, O-R10 (g)), unless a chart value overrides one
//!    (O-R10 (h): `EMBED_MODEL_QUERY_PROMPT`, `EMBED_MODEL_DOCUMENT_PROMPT`,
//!    `EMBED_MODEL_MAX_SEQ_LENGTH`; each set one wins over the files);
//! 6. builds the tokenizer, truncating at that limit and padding nothing, and
//!    the family's encoder ([`adapter`]).
//!
//! The model is on a local volume when the process starts, so it is not a lazy
//! dependency: every failure here refuses the boot.

mod adapter;
mod files;
mod settings;

use std::path::PathBuf;

use serde_json::Value;

pub use adapter::Encoder;
pub use files::{ModelFiles, MANIFEST_FILES, OPTIONAL_FILES};
pub use settings::{
    Family, Settings, SettingsError, INFERENCE_BATCH_SIZE, INFERENCE_CONCURRENCY,
    INFERENCE_THREADS, MAX_BATCH_SIZE, MAX_CONCURRENCY, MAX_SEQ_LENGTH, MAX_THREADS, MODEL_DIR,
    MODEL_DOCUMENT_PROMPT, MODEL_FAMILY, MODEL_ID, MODEL_MAX_SEQ_LENGTH, MODEL_QUERY_PROMPT,
    MODEL_REVISION, MODEL_SHA256, OVERRIDES, VARIABLES,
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
    /// The O-R10 (h) overrides in effect, as one canonical JSON object of the
    /// chart values set (`queryPrompt`, `documentPrompt`, `maxSeqLength`), or
    /// `None` when none is. They change the vectors but not the digest, so the
    /// cache keys on them too (`cache.rs`).
    pub overrides: Option<String>,
    /// The checkpoint the service reports (`checkpoint_sha256`), computed once
    /// at boot by [`checkpoint`]: the manifest digest when no override is in
    /// effect, else a digest over the manifest digest and the overrides.
    pub checkpoint: String,
}

/// The separator between the manifest digest and the canonical overrides in
/// the checkpoint derivation: one `\n` byte. Neither side holds one (a hex
/// digest, and a JSON object whose strings escape newlines).
const CHECKPOINT_SEPARATOR: &str = "\n";

/// The checkpoint a model reports (ADR-1804). With no override it is `digest`
/// itself, so no existing install changes. With any it is the lowercase hex
/// SHA-256 of `digest`, [`CHECKPOINT_SEPARATOR`], then the canonical
/// overrides string (`ModelInfo::overrides`, the same one the cache key
/// carries), so two pods whose vectors differ never report one value.
pub fn checkpoint(digest: &str, overrides: Option<&str>) -> String {
    use sha2::{Digest, Sha256};
    let Some(overrides) = overrides else {
        return digest.to_string();
    };
    let hash = Sha256::digest(format!("{digest}{CHECKPOINT_SEPARATOR}{overrides}").as_bytes());
    hash.iter().map(|b| format!("{b:02x}")).collect()
}

/// How token vectors become one text vector, as `1_Pooling/config.json`
/// states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    Mean,
    Cls,
}

/// The prefixes a text gets before it is tokenized, by kind: the
/// sentence-transformers `prompts` in `config_sentence_transformers.json`
/// (O-R10 (g)). NEVER a table keyed by model id (ADR-1820): a model whose
/// files state no prompt gets none.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Prompts {
    /// `prompts.query`.
    pub query: String,
    /// `prompts.document`, or else `prompts.passage`.
    pub document: String,
}

/// A loaded model: its description, its tokenizer, its encoder, its pooling,
/// its prompts and its sequence limit.
#[derive(Debug)]
pub struct Model {
    info: ModelInfo,
    tokenizer: tokenizers::Tokenizer,
    encoder: Encoder,
    pooling: Pooling,
    prompts: Prompts,
    max_tokens: usize,
    pad_id: u32,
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

    pub fn prompts(&self) -> &Prompts {
        &self.prompts
    }

    /// The sequence limit in tokens, special tokens included: a longer text is
    /// truncated to it and marked.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// The id a sub-batch pads a shorter text with (`config.json`'s
    /// `pad_token_id`). The attention mask hides it.
    pub fn pad_id(&self) -> u32 {
        self.pad_id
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
    #[error(
        "{MODEL_MAX_SEQ_LENGTH}={limit} passes the model's position table: {}/config.json \
         states max_position_embeddings {positions}, so the encoder cannot embed a text that \
         long. Set `model.maxSeqLength` to at most {positions}, or remove it to use the \
         model's own limit (O-R10 (h))",
        dir.display()
    )]
    Override {
        dir: PathBuf,
        limit: usize,
        positions: u64,
    },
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

    let prompts = prompts(&files, settings)?;
    let (max_tokens, pad_id) = limits(&files, &config, settings.max_seq_length)?;
    let tokenizer = tokenizer(&files, max_tokens)?;
    let weights = files.take("model.safetensors");
    let encoder =
        adapter::load(settings.family, config, weights).map_err(|reason| LoadError::Invalid {
            path: files.dir().join("model.safetensors"),
            reason,
        })?;

    let overrides = overrides(settings);
    Ok(Model {
        info: ModelInfo {
            checkpoint: checkpoint(&actual, overrides.as_deref()),
            id: settings.id.clone(),
            family: settings.family,
            revision: settings.revision.clone(),
            digest: actual,
            dimension,
            overrides,
        },
        tokenizer,
        encoder,
        pooling,
        prompts,
        max_tokens,
        pad_id,
    })
}

/// The tokenizer, truncating at `max_tokens` and padding nothing: a published
/// `tokenizer.json` may carry its own truncation and a fixed padding length,
/// and neither is the model's sequence limit. Inference pads each sub-batch to
/// its own longest text.
fn tokenizer(files: &ModelFiles, max_tokens: usize) -> Result<tokenizers::Tokenizer, LoadError> {
    let invalid = |reason: String| LoadError::Invalid {
        path: files.path("tokenizer.json"),
        reason,
    };
    let mut tokenizer = tokenizers::Tokenizer::from_bytes(files.get("tokenizer.json"))
        .map_err(|e| invalid(e.to_string()))?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(tokenizers::TruncationParams {
            max_length: max_tokens,
            ..Default::default()
        }))
        .map_err(|e| invalid(format!("cannot truncate at {max_tokens} tokens: {e}")))?;
    Ok(tokenizer)
}

/// The O-R10 (h) overrides `settings` carries, as one JSON object keyed by
/// chart value, or `None` when none is set. `serde_json` sorts the keys, so
/// the same overrides always give the same string.
fn overrides(settings: &Settings) -> Option<String> {
    let mut set = serde_json::Map::new();
    if let Some(p) = &settings.query_prompt {
        set.insert("queryPrompt".into(), Value::from(p.as_str()));
    }
    if let Some(p) = &settings.document_prompt {
        set.insert("documentPrompt".into(), Value::from(p.as_str()));
    }
    if let Some(n) = settings.max_seq_length {
        set.insert("maxSeqLength".into(), Value::from(n));
    }
    (!set.is_empty()).then(|| Value::Object(set).to_string())
}

/// The prompts: each set override (O-R10 (h)) wins; otherwise the one
/// `config_sentence_transformers.json` states, if the model ships it (O-R10
/// (g)). A prompt in the file that is not a string is refused rather than
/// ignored.
fn prompts(files: &ModelFiles, settings: &Settings) -> Result<Prompts, LoadError> {
    let from_files = prompts_in_files(files)?;
    Ok(Prompts {
        query: match &settings.query_prompt {
            Some(p) => p.clone(),
            None => from_files.query,
        },
        document: match &settings.document_prompt {
            Some(p) => p.clone(),
            None => from_files.document,
        },
    })
}

/// The prompts `config_sentence_transformers.json` states, if the model ships
/// it.
fn prompts_in_files(files: &ModelFiles) -> Result<Prompts, LoadError> {
    const FILE: &str = "config_sentence_transformers.json";
    let Some(bytes) = files.optional(FILE) else {
        return Ok(Prompts::default());
    };
    let invalid = |reason: String| LoadError::Invalid {
        path: files.path(FILE),
        reason,
    };
    let module: Value =
        serde_json::from_slice(bytes).map_err(|e| invalid(format!("not JSON: {e}")))?;
    let prompts = module.get("prompts").cloned().unwrap_or(Value::Null);
    let prompt = |key: &str| -> Result<Option<String>, LoadError> {
        match prompts.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(p)) => Ok(Some(p.clone())),
            Some(other) => Err(invalid(format!("prompts.{key} is {other}, not a string"))),
        }
    };
    Ok(Prompts {
        query: prompt("query")?.unwrap_or_default(),
        document: match prompt("document")? {
            Some(p) => p,
            None => prompt("passage")?.unwrap_or_default(),
        },
    })
}

/// The sequence limit and the pad id. The limit is the `model.maxSeqLength`
/// override when one is set (O-R10 (h)), else `sentence_bert_config.json`'s
/// `max_seq_length` when the model ships it, else `config.json`'s
/// `max_position_embeddings`; it may not pass the position table.
fn limits(
    files: &ModelFiles,
    config: &Value,
    stated: Option<usize>,
) -> Result<(usize, u32), LoadError> {
    const FILE: &str = "sentence_bert_config.json";
    let config_invalid = |reason: String| LoadError::Invalid {
        path: files.path("config.json"),
        reason,
    };
    let positions = config
        .get("max_position_embeddings")
        .and_then(Value::as_u64)
        .ok_or_else(|| config_invalid("it states no max_position_embeddings".to_string()))?;
    let pad_id = config
        .get("pad_token_id")
        .and_then(Value::as_u64)
        .and_then(|p| u32::try_from(p).ok())
        .ok_or_else(|| config_invalid("it states no pad_token_id".to_string()))?;
    if let Some(limit) = stated {
        if u64::try_from(limit).map_or(true, |l| l > positions) {
            return Err(LoadError::Override {
                dir: files.dir().to_path_buf(),
                limit,
                positions,
            });
        }
        return Ok((limit, pad_id));
    }
    let limit = match files.optional(FILE) {
        None => positions,
        Some(bytes) => {
            let invalid = |reason: String| LoadError::Invalid {
                path: files.path(FILE),
                reason,
            };
            let module: Value =
                serde_json::from_slice(bytes).map_err(|e| invalid(format!("not JSON: {e}")))?;
            let limit = module
                .get("max_seq_length")
                .and_then(Value::as_u64)
                .filter(|n| *n >= 2)
                .ok_or_else(|| invalid("it states no max_seq_length of at least 2".to_string()))?;
            if limit > positions {
                return Err(invalid(format!(
                    "its max_seq_length {limit} passes config.json's max_position_embeddings \
                     {positions}"
                )));
            }
            limit
        }
    };
    let limit = usize::try_from(limit)
        .map_err(|_| config_invalid(format!("the sequence limit {limit} is too large")))?;
    Ok((limit, pad_id))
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
