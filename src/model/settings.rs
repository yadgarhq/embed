//! The eight `EMBED_*` variables that name the model and size the pool, and
//! the three optional ones that override what the model's files state.
//!
//! **NO COMPILED-IN DEFAULT for any of them (ADR-0569).** The chart renders
//! each of the eight from a schema-declared value, and an absent or empty one
//! refuses the boot, naming the variable and the chart value an operator
//! edits. An absent override is not a default either: it means the model's
//! own files, which the chart pins by digest ([`OVERRIDES`]). Nothing
//! here touches the filesystem, so a bad family or pool size is refused before
//! any model file is read.

use std::fmt;
use std::path::PathBuf;

/// Where the pod mounts the model (`model.dir`).
pub const MODEL_DIR: &str = "EMBED_MODEL_DIR";
/// The model's name, as the response reports it (`model.id`).
pub const MODEL_ID: &str = "EMBED_MODEL_ID";
/// Which family adapter loads it (`model.family`, ADR-1820).
pub const MODEL_FAMILY: &str = "EMBED_MODEL_FAMILY";
/// The checkpoint revision the artifact was built from (`model.revision`).
pub const MODEL_REVISION: &str = "EMBED_MODEL_REVISION";
/// The manifest digest the model must have (`model.digest`, ADR-1658).
pub const MODEL_SHA256: &str = "EMBED_MODEL_SHA256";
/// Threads for inference (`inferenceThreads`).
pub const INFERENCE_THREADS: &str = "EMBED_INFERENCE_THREADS";
/// Requests inferring at once (`inferenceConcurrency`).
pub const INFERENCE_CONCURRENCY: &str = "EMBED_INFERENCE_CONCURRENCY";
/// Texts per forward pass (`inferenceBatchSize`, #1341).
pub const INFERENCE_BATCH_SIZE: &str = "EMBED_INFERENCE_BATCH_SIZE";

/// O-R10 (h): the query prefix, overriding the model files' `prompts.query`
/// (`model.queryPrompt`). Optional: unset means the files' value.
pub const MODEL_QUERY_PROMPT: &str = "EMBED_MODEL_QUERY_PROMPT";
/// O-R10 (h): the document prefix, overriding the model files'
/// `prompts.document` or `prompts.passage` (`model.documentPrompt`).
pub const MODEL_DOCUMENT_PROMPT: &str = "EMBED_MODEL_DOCUMENT_PROMPT";
/// O-R10 (h): the sequence limit in tokens, overriding
/// `sentence_bert_config.json`'s `max_seq_length` (`model.maxSeqLength`).
pub const MODEL_MAX_SEQ_LENGTH: &str = "EMBED_MODEL_MAX_SEQ_LENGTH";

/// The largest sequence-limit override, and the chart schema's
/// `model.maxSeqLength` `maximum`. Boot also refuses one past the model's
/// own position table.
pub const MAX_SEQ_LENGTH: usize = 1_048_576;

/// THE THREE OVERRIDES (O-R10 (h)) and the chart value that renders each.
/// NOT IN [`VARIABLES`]: each is optional, and ABSENT MEANS THE MODEL'S FILES
/// (O-R10 (g)), which the chart pins by digest. That is the source an unset
/// override falls back to, never a value compiled in here (ADR-0569). A set
/// prompt is read verbatim, the empty one included: `""` strips the prefix the
/// files state.
pub const OVERRIDES: [(&str, &str); 3] = [
    (MODEL_QUERY_PROMPT, "model.queryPrompt"),
    (MODEL_DOCUMENT_PROMPT, "model.documentPrompt"),
    (MODEL_MAX_SEQ_LENGTH, "model.maxSeqLength"),
];

/// The largest sub-batch: the request limit, 64 texts (#1341).
pub const MAX_BATCH_SIZE: usize = 64;

/// The most inference threads, and the chart schema's `inferenceThreads`
/// `maximum`: the binary refuses nothing the chart admits, and admits nothing
/// the chart refuses (`tests/boot.rs` reads the schema).
pub const MAX_THREADS: usize = 1024;

/// The most inference permits: `inferenceConcurrency`'s schema `maximum`.
pub const MAX_CONCURRENCY: usize = 1024;

/// Each variable and the chart value that renders it, in the order boot reads
/// them. `Settings::from_lookup` reads them by index, in this order.
pub const VARIABLES: [(&str, &str); 8] = [
    (MODEL_DIR, "model.dir"),
    (MODEL_ID, "model.id"),
    (MODEL_FAMILY, "model.family"),
    (MODEL_REVISION, "model.revision"),
    (MODEL_SHA256, "model.digest"),
    (INFERENCE_THREADS, "inferenceThreads"),
    (INFERENCE_CONCURRENCY, "inferenceConcurrency"),
    (INFERENCE_BATCH_SIZE, "inferenceBatchSize"),
];

/// The model families this build can load (ADR-1820). Adding one is a code
/// change; choosing a model within one is a values change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// `BertModel`, the encoder of the BERT checkpoints.
    Bert,
    /// `ModernBert`, with the config and tensor-name adapters (F6).
    ModernBert,
}

impl Family {
    /// The spelling the chart value and `config.json`'s `model_type` use.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bert => "bert",
            Self::ModernBert => "modernbert",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value {
            "bert" => Some(Self::Bert),
            "modernbert" => Some(Self::ModernBert),
            _ => None,
        }
    }
}

impl fmt::Display for Family {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What boot was told about the model and the pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    pub dir: PathBuf,
    pub id: String,
    pub family: Family,
    pub revision: String,
    /// Lowercase hex, 64 digits.
    pub sha256: String,
    pub threads: usize,
    pub concurrency: usize,
    pub batch_size: usize,
    /// O-R10 (h) overrides; `None` is the model files' value.
    pub query_prompt: Option<String>,
    pub document_prompt: Option<String>,
    pub max_seq_length: Option<usize>,
}

/// Why the settings were refused. Every sentence starts with the variable, and
/// names the chart value that renders it.
#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    #[error(
        "{var} is NOT SET. It has no compiled-in default (ADR-0569): this process reads it \
         from the environment alone and refuses to start rather than invent a value. The \
         chart renders it from `{chart}`."
    )]
    Unset {
        var: &'static str,
        chart: &'static str,
    },
    #[error(
        "{var} is set but EMPTY. It has no compiled-in default (ADR-0569), so there is \
         nothing to fall back to. The chart renders it from `{chart}`; a values override \
         that nulls it produces exactly this."
    )]
    Empty {
        var: &'static str,
        chart: &'static str,
    },
    #[error(
        "{MODEL_FAMILY} is \"{value}\", which is not a supported model family. This build \
         loads `bert` and `modernbert` (ADR-1820); adding a family is a code change. Set \
         `model.family`."
    )]
    Family { value: String },
    #[error(
        "{MODEL_SHA256} is \"{value}\", which is not a SHA-256: 64 lowercase hex digits. It \
         is the model's manifest digest, rendered from `model.digest`."
    )]
    Digest { value: String },
    #[error("{var} is \"{value}\", which is not {wanted}. Set `{chart}`.")]
    Number {
        var: &'static str,
        chart: &'static str,
        value: String,
        wanted: String,
    },
}

impl Settings {
    /// The settings in the process environment.
    pub fn from_env() -> Result<Self, SettingsError> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// The settings `lookup` answers, refusing the first one that is absent,
    /// empty or out of range.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, SettingsError> {
        let get = |index: usize| -> Result<String, SettingsError> {
            let (var, chart) = VARIABLES[index];
            match lookup(var) {
                None => Err(SettingsError::Unset { var, chart }),
                Some(value) if value.is_empty() => Err(SettingsError::Empty { var, chart }),
                Some(value) => Ok(value),
            }
        };
        let dir = PathBuf::from(get(0)?);
        let id = get(1)?;
        let family_value = get(2)?;
        let family = Family::parse(&family_value).ok_or(SettingsError::Family {
            value: family_value,
        })?;
        let revision = get(3)?;
        let sha256 = get(4)?;
        if sha256.len() != 64
            || !sha256
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(SettingsError::Digest { value: sha256 });
        }
        let threads = number(VARIABLES[5], &get(5)?, MAX_THREADS)?;
        let concurrency = number(VARIABLES[6], &get(6)?, MAX_CONCURRENCY)?;
        let batch_size = number(VARIABLES[7], &get(7)?, MAX_BATCH_SIZE)?;
        let query_prompt = lookup(OVERRIDES[0].0);
        let document_prompt = lookup(OVERRIDES[1].0);
        let max_seq_length = match lookup(OVERRIDES[2].0) {
            None => None,
            Some(value) => Some(bounded(OVERRIDES[2], &value, 2, MAX_SEQ_LENGTH)?),
        };
        Ok(Self {
            dir,
            id,
            family,
            revision,
            sha256,
            threads,
            concurrency,
            batch_size,
            query_prompt,
            document_prompt,
            max_seq_length,
        })
    }
}

/// A whole number from 1 to `max`, for the variable and chart value given.
fn number(
    named: (&'static str, &'static str),
    value: &str,
    max: usize,
) -> Result<usize, SettingsError> {
    bounded(named, value, 1, max)
}

/// A whole number from `min` to `max`, for the variable and chart value given.
fn bounded(
    (var, chart): (&'static str, &'static str),
    value: &str,
    min: usize,
    max: usize,
) -> Result<usize, SettingsError> {
    match value.parse::<usize>() {
        Ok(n) if (min..=max).contains(&n) => Ok(n),
        _ => Err(SettingsError::Number {
            var,
            chart,
            value: value.to_string(),
            wanted: format!("a whole number from {min} to {max}"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> Vec<(&'static str, String)> {
        vec![
            (MODEL_DIR, "/models/embed".to_string()),
            (MODEL_ID, "org/name".to_string()),
            (MODEL_FAMILY, "modernbert".to_string()),
            (MODEL_REVISION, "abc".to_string()),
            (MODEL_SHA256, "a".repeat(64)),
            (INFERENCE_THREADS, "2".to_string()),
            (INFERENCE_CONCURRENCY, "1".to_string()),
            (INFERENCE_BATCH_SIZE, "8".to_string()),
        ]
    }

    fn parse(vars: &[(&'static str, String)]) -> Result<Settings, SettingsError> {
        Settings::from_lookup(|k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone()))
    }

    #[test]
    fn a_complete_environment_is_read_verbatim() {
        let settings = parse(&full()).unwrap();
        assert_eq!(settings.family, Family::ModernBert);
        assert_eq!(settings.dir, PathBuf::from("/models/embed"));
        assert_eq!(
            (settings.threads, settings.concurrency, settings.batch_size),
            (2, 1, 8)
        );
    }

    #[test]
    fn each_refusal_names_the_chart_value() {
        for (var, chart) in VARIABLES {
            let vars: Vec<_> = full().into_iter().filter(|(k, _)| *k != var).collect();
            let error = parse(&vars).unwrap_err().to_string();
            assert!(error.starts_with(&format!("{var} is NOT SET")), "{error}");
            assert!(error.contains(&format!("`{chart}`")), "{error}");
        }
    }

    /// O-R10 (h): ABSENT MEANS THE MODEL'S FILES. None of the three override
    /// variables is required, and an environment with none of them reads as
    /// no override at all, never as a compiled-in value.
    #[test]
    fn the_overrides_are_absent_when_unset() {
        let settings = parse(&full()).unwrap();
        assert_eq!(settings.query_prompt, None);
        assert_eq!(settings.document_prompt, None);
        assert_eq!(settings.max_seq_length, None);
        for (var, _) in OVERRIDES {
            assert!(
                !VARIABLES.iter().any(|(v, _)| *v == var),
                "{var} is optional"
            );
        }
    }

    /// A SET PROMPT IS READ VERBATIM, THE EMPTY ONE INCLUDED: `""` is the
    /// override that strips a prefix the model's files state, so it is never
    /// read as "unset". The sequence limit is a whole number.
    #[test]
    fn a_set_override_is_read_verbatim_and_an_empty_prompt_is_an_override() {
        let mut vars = full();
        vars.push((MODEL_QUERY_PROMPT, "search: ".to_string()));
        vars.push((MODEL_DOCUMENT_PROMPT, String::new()));
        vars.push((MODEL_MAX_SEQ_LENGTH, "128".to_string()));
        let settings = parse(&vars).unwrap();
        assert_eq!(settings.query_prompt.as_deref(), Some("search: "));
        assert_eq!(settings.document_prompt.as_deref(), Some(""));
        assert_eq!(settings.max_seq_length, Some(128));
    }

    #[test]
    fn a_sequence_limit_that_is_not_a_whole_number_from_2_is_refused_naming_the_chart_value() {
        for bad in ["", "0", "1", "abc", "16.5", "-3", "1048577"] {
            let mut vars = full();
            vars.push((MODEL_MAX_SEQ_LENGTH, bad.to_string()));
            let error = parse(&vars).unwrap_err().to_string();
            assert!(error.starts_with(MODEL_MAX_SEQ_LENGTH), "{bad:?}: {error}");
            assert!(error.contains("`model.maxSeqLength`"), "{bad:?}: {error}");
        }
        for good in ["2", "1048576"] {
            let mut vars = full();
            vars.push((MODEL_MAX_SEQ_LENGTH, good.to_string()));
            assert!(parse(&vars).is_ok(), "{good}");
        }
    }

    #[test]
    fn a_digest_that_is_not_64_lowercase_hex_is_refused() {
        for bad in ["A".repeat(64), "a".repeat(63), "g".repeat(64)] {
            let mut vars = full();
            vars.retain(|(k, _)| *k != MODEL_SHA256);
            vars.push((MODEL_SHA256, bad.clone()));
            let error = parse(&vars).unwrap_err().to_string();
            assert!(error.contains(&bad), "{error}");
        }
    }
}
