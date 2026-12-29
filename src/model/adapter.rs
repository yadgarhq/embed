//! One adapter per model family (ADR-1820): each turns the model's files into
//! a candle encoder. Adding a family is a code change here; choosing a model
//! within one is a values change.
//!
//! - `bert`: candle's `BertModel`, which finds a `bert.` or `model_type`
//!   prefix on its own.
//! - `modernbert`: candle's `ModernBert` behind two adapters (F6, R0's
//!   method). The CONFIG adapter maps a published checkpoint's
//!   `rope_parameters` onto the `global_rope_theta` and `local_rope_theta`
//!   candle requires. It leaves the classifier keys alone: candle 0.11.1's
//!   `classifier_config` is a `#[serde(flatten)] Option`, so a published
//!   `label2id` with integer values parses to `None` rather than failing, and
//!   the encoder never reads it (`tests/model.rs` loads such a config).
//!   The TENSOR-NAME adapter strips the `model.` prefix candle asks for when
//!   the checkpoint's tensors carry none.
//!
//! The weights load as f32 on the CPU, from the bytes `files` read: the crate
//! forbids `unsafe`, so the memory-mapped loader is not used.

use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use candle_transformers::models::{bert, modernbert};
use serde_json::Value;

use super::Family;

/// A loaded encoder, by family.
pub enum Encoder {
    Bert(bert::BertModel),
    ModernBert(modernbert::ModernBert),
}

impl std::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bert(_) => f.write_str("Encoder::Bert"),
            Self::ModernBert(_) => f.write_str("Encoder::ModernBert"),
        }
    }
}

/// The name ModernBERT's first tensor has when it carries candle's prefix.
const MODERNBERT_PREFIXED: &str = "model.embeddings.tok_embeddings.weight";

/// Build `family`'s encoder from `config` (the parsed `config.json`) and the
/// safetensors bytes. An error is a sentence for the boot refusal.
pub fn load(family: Family, config: Value, weights: Vec<u8>) -> Result<Encoder, String> {
    let vb = VarBuilder::from_buffered_safetensors(weights, DType::F32, &Device::Cpu)
        .map_err(|e| format!("model.safetensors is not a safetensors file: {e}"))?;
    match family {
        Family::Bert => {
            let config: bert::Config = serde_json::from_value(config)
                .map_err(|e| format!("config.json is not a BERT config: {e}"))?;
            bert::BertModel::load(vb, &config)
                .map(Encoder::Bert)
                .map_err(|e| format!("the BERT encoder did not load: {e}"))
        }
        Family::ModernBert => {
            let config: modernbert::Config = serde_json::from_value(modernbert_config(config)?)
                .map_err(|e| format!("config.json is not a ModernBERT config: {e}"))?;
            let vb = if vb.contains_tensor(MODERNBERT_PREFIXED) {
                vb
            } else {
                vb.rename_f(|name| name.strip_prefix("model.").unwrap_or(name).to_string())
            };
            modernbert::ModernBert::load(vb, &config)
                .map(Encoder::ModernBert)
                .map_err(|e| format!("the ModernBERT encoder did not load: {e}"))
        }
    }
}

/// The config adapter: a published ModernBERT `config.json` in the shape
/// candle's `Config` reads.
fn modernbert_config(mut config: Value) -> Result<Value, String> {
    let object = config
        .as_object_mut()
        .ok_or("config.json is not a JSON object")?;
    for (candle_key, attention) in [
        ("global_rope_theta", "full_attention"),
        ("local_rope_theta", "sliding_attention"),
    ] {
        if object.contains_key(candle_key) {
            continue;
        }
        let theta = object
            .get("rope_parameters")
            .and_then(|p| p.get(attention))
            .and_then(|a| a.get("rope_theta"))
            .cloned()
            .ok_or(format!(
                "config.json states neither {candle_key} nor \
                 rope_parameters.{attention}.rope_theta"
            ))?;
        object.insert(candle_key.to_string(), theta);
    }
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_config_adapter_maps_rope_parameters_and_keeps_the_classifier_keys() {
        let adapted = modernbert_config(serde_json::json!({
            "rope_parameters": {
                "full_attention": {"rope_theta": 160000.0},
                "sliding_attention": {"rope_theta": 10000.0},
            },
            "label2id": {"LABEL_0": 0},
            "id2label": {"0": "LABEL_0"},
            "classifier_pooling": "mean",
        }))
        .unwrap();
        assert_eq!(adapted["global_rope_theta"], 160000.0);
        assert_eq!(adapted["local_rope_theta"], 10000.0);
        assert_eq!(adapted["label2id"], serde_json::json!({"LABEL_0": 0}));
        assert_eq!(adapted["classifier_pooling"], "mean");
    }

    #[test]
    fn a_stated_theta_is_kept() {
        let adapted = modernbert_config(serde_json::json!({
            "global_rope_theta": 1.0,
            "local_rope_theta": 2.0,
            "rope_parameters": {
                "full_attention": {"rope_theta": 160000.0},
                "sliding_attention": {"rope_theta": 10000.0},
            },
        }))
        .unwrap();
        assert_eq!(adapted["global_rope_theta"], 1.0);
        assert_eq!(adapted["local_rope_theta"], 2.0);
    }

    #[test]
    fn a_config_with_no_theta_is_refused_naming_it() {
        let error = modernbert_config(serde_json::json!({"global_rope_theta": 1.0})).unwrap_err();
        assert!(error.contains("local_rope_theta"), "{error}");
    }
}
