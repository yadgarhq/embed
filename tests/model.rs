//! The model this service loads at boot: both family adapters, the manifest
//! digest and every refusal (E1; ADR-1820, ADR-1658's digest half).
//!
//! **TWO TINY RANDOM-WEIGHT ENCODERS, ONE PER FAMILY** (ADR-1659, P13), read
//! from `EMBED_TEST_MODEL_DIR_BERT` and `EMBED_TEST_MODEL_DIR_MODERNBERT`. Each
//! case fails, never skips, when its directory is unset (`support`).
//!
//! THE DIGEST EACH CASE EXPECTS IS COMPUTED BY `support::manifest_digest`, from
//! the plan's definition, and never by the crate: a crate that hashed the wrong
//! files, or the right files in the wrong shape, disagrees with it.

mod support;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use support::{manifest_digest, test_model_dir, BERT, MODERNBERT};
use yadgar_embed::model::{self, Family, Settings};

/// The settings a deployment renders, for the model in `dir`.
fn settings(dir: &Path, family: Family, sha256: &str) -> Settings {
    let vars = [
        ("EMBED_MODEL_DIR", dir.display().to_string()),
        ("EMBED_MODEL_ID", "test/tiny".to_string()),
        ("EMBED_MODEL_FAMILY", family.to_string()),
        ("EMBED_MODEL_REVISION", "abc123".to_string()),
        ("EMBED_MODEL_SHA256", sha256.to_string()),
        ("EMBED_INFERENCE_THREADS", "2".to_string()),
        ("EMBED_INFERENCE_CONCURRENCY", "1".to_string()),
        ("EMBED_INFERENCE_BATCH_SIZE", "8".to_string()),
    ];
    Settings::from_lookup(|k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone()))
        .expect("a complete configuration")
}

/// A scratch copy of a model directory, deleted on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn copy_of(source: &Path) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "yadgar-embed-model-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        for file in support::MANIFEST_FILES {
            let to = root.join(file);
            std::fs::create_dir_all(to.parent().unwrap()).unwrap();
            std::fs::copy(source.join(file), &to).unwrap();
        }
        Self(root)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One hex digit changed: the smallest difference a digest can have.
fn one_digit_off(digest: &str) -> String {
    let mut chars: Vec<char> = digest.chars().collect();
    chars[0] = if chars[0] == '0' { '1' } else { '0' };
    chars.into_iter().collect()
}

#[test]
fn each_tiny_encoder_loads_through_its_own_family_adapter() {
    for (var, family) in [(BERT, Family::Bert), (MODERNBERT, Family::ModernBert)] {
        let dir = test_model_dir(var);
        let digest = manifest_digest(&dir);
        let loaded = model::load(&settings(&dir, family, &digest))
            .unwrap_or_else(|e| panic!("{var} must load as {family}: {e}"));
        let info = loaded.info();
        assert_eq!(info.family, family);
        assert_eq!(
            info.dimension, 32,
            "the tiny encoders have hidden size 32 (generate.py)"
        );
        assert_eq!(
            info.digest, digest,
            "the boot digest is the manifest digest"
        );
        assert_eq!(info.id, "test/tiny");
        assert_eq!(info.revision, "abc123");
    }
}

#[test]
fn the_modernbert_encoder_under_the_bert_family_is_refused_naming_both() {
    let dir = test_model_dir(MODERNBERT);
    let error = model::load(&settings(&dir, Family::Bert, &manifest_digest(&dir)))
        .expect_err("a ModernBERT model must not load through the BERT adapter")
        .to_string();
    assert!(error.contains("bert"), "names the family: {error}");
    assert!(
        error.contains(&dir.display().to_string()),
        "names the model directory: {error}"
    );
    assert!(
        error.contains("modernbert"),
        "names what the directory holds: {error}"
    );
}

#[test]
fn a_digest_one_hex_digit_off_is_refused_naming_the_directory_and_both_digests() {
    let dir = test_model_dir(BERT);
    let actual = manifest_digest(&dir);
    let stated = one_digit_off(&actual);
    let error = model::load(&settings(&dir, Family::Bert, &stated))
        .expect_err("a wrong digest must refuse the boot")
        .to_string();
    assert!(error.contains(&dir.display().to_string()), "{error}");
    assert!(error.contains(&stated), "names the stated digest: {error}");
    assert!(
        error.contains(&actual),
        "names the computed digest: {error}"
    );
}

/// EVERY FILE THE LOADER READS IS IN THE DIGEST: one byte changed in any of
/// them, under the digest of the unchanged directory, refuses the boot.
#[test]
fn one_byte_changed_in_any_manifest_file_is_refused() {
    let source = test_model_dir(BERT);
    let digest = manifest_digest(&source);
    for file in support::MANIFEST_FILES {
        let scratch = Scratch::copy_of(&source);
        let path = scratch.0.join(file);
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        std::fs::write(&path, bytes).unwrap();
        let error = model::load(&settings(&scratch.0, Family::Bert, &digest))
            .err()
            .unwrap_or_else(|| panic!("a changed {file} must refuse the boot"))
            .to_string();
        assert!(error.contains(&digest), "{file}: {error}");
    }
}

#[test]
fn a_missing_model_directory_is_refused_naming_the_path() {
    let dir = std::env::temp_dir().join("yadgar-embed-no-such-model-directory");
    let error = model::load(&settings(&dir, Family::Bert, &"0".repeat(64)))
        .expect_err("a missing directory must refuse the boot")
        .to_string();
    assert!(error.contains(&dir.display().to_string()), "{error}");
}

#[test]
fn a_missing_manifest_file_is_refused_naming_it() {
    let source = test_model_dir(BERT);
    let scratch = Scratch::copy_of(&source);
    std::fs::remove_file(scratch.0.join("tokenizer.json")).unwrap();
    let error = model::load(&settings(&scratch.0, Family::Bert, &"0".repeat(64)))
        .expect_err("a missing tokenizer must refuse the boot")
        .to_string();
    assert!(
        error.contains(&scratch.0.join("tokenizer.json").display().to_string()),
        "{error}"
    );
}

/// THE MODERNBERT ADAPTER LOADS A CHECKPOINT AS PUBLISHED (F6). A published
/// ModernBERT sentence encoder names its tensors without the `model.` prefix
/// candle asks for, states its rope thetas under `rope_parameters`, and may
/// carry an integer `label2id`. This case rewrites the tiny encoder into that
/// shape and loads it through the config adapter and the tensor-name adapter.
#[test]
fn the_modernbert_adapter_loads_the_published_checkpoint_layout() {
    let source = test_model_dir(MODERNBERT);
    let scratch = Scratch::copy_of(&source);

    let weights = std::fs::read(scratch.0.join("model.safetensors")).unwrap();
    let tensors = candle_core::safetensors::load_buffer(&weights, &candle_core::Device::Cpu)
        .expect("the tiny weights parse");
    let renamed: std::collections::HashMap<String, candle_core::Tensor> = tensors
        .into_iter()
        .map(|(name, tensor)| {
            let bare = name
                .strip_prefix("model.")
                .expect("the tiny encoder uses candle's names")
                .to_string();
            (bare, tensor)
        })
        .collect();
    candle_core::safetensors::save(&renamed, scratch.0.join("model.safetensors")).unwrap();

    let config_path = scratch.0.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
    let object = config.as_object_mut().unwrap();
    let global = object.remove("global_rope_theta").unwrap();
    let local = object.remove("local_rope_theta").unwrap();
    object.insert(
        "rope_parameters".to_string(),
        serde_json::json!({
            "full_attention": {"rope_theta": global, "rope_type": "default"},
            "sliding_attention": {"rope_theta": local, "rope_type": "default"},
        }),
    );
    object.insert("label2id".to_string(), serde_json::json!({"LABEL_0": 0}));
    object.insert("id2label".to_string(), serde_json::json!({"0": "LABEL_0"}));
    object.insert("classifier_pooling".to_string(), serde_json::json!("mean"));
    std::fs::write(&config_path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();

    let loaded = model::load(&settings(
        &scratch.0,
        Family::ModernBert,
        &manifest_digest(&scratch.0),
    ))
    .unwrap_or_else(|e| panic!("the published layout must load: {e}"));
    assert_eq!(loaded.info().dimension, 32);
}
