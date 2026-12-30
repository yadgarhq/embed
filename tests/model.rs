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

use std::path::Path;

use support::{manifest_digest, test_model_dir, Scratch, BERT, MODERNBERT};
use yadgar_embed::model::{self, Family, Pooling, Settings};

/// The settings a deployment renders, for the model in `dir`.
fn settings(dir: &Path, family: Family, sha256: &str) -> Settings {
    support::settings(dir, family, sha256, 8)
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

/// AN EMPTY MODEL DIRECTORY REFUSES THE BOOT, NAMING THE FIRST MISSING
/// MANIFEST FILE BY PATH (E2; O-R10, #1369 variant A2). An image volume over
/// an artifact containerd cannot unpack mounts EMPTY with no error, so an
/// empty directory is a real deployment state, not a hypothetical one.
///
/// MUTATION: make `ModelFiles::read` skip a file it cannot read, and this case
/// fails at the digest instead, naming no path.
#[test]
fn an_empty_model_directory_is_refused_naming_the_first_missing_file() {
    let scratch = Scratch::empty();
    let error = model::load(&settings(&scratch.0, Family::Bert, &"0".repeat(64)))
        .expect_err("an empty model directory must refuse the boot")
        .to_string();
    let first = scratch.0.join("1_Pooling/config.json");
    assert!(
        error.contains(&first.display().to_string()),
        "names the first manifest file, sorted: {error}"
    );
}

/// The `1_Pooling/config.json` of a tiny encoder, with the given modes on.
fn pooling_module(modes: &[&str], width: u64) -> String {
    let mut module = serde_json::json!({
        "pooling_mode_cls_token": false,
        "pooling_mode_mean_tokens": false,
        "pooling_mode_max_tokens": false,
        "pooling_mode_mean_sqrt_len_tokens": false,
        "word_embedding_dimension": width,
    });
    for mode in modes {
        module[*mode] = serde_json::json!(true);
    }
    module.to_string()
}

/// THE POOLING IS THE ONE THE MODEL'S FILES NAME (#1376 item 1). Both tiny
/// encoders ship mean pooling; a copy whose module turns on the CLS token
/// loads as `Cls`.
///
/// MUTATION m7: swap `Pooling::Mean` and `Pooling::Cls` in `model::pooling`,
/// and both halves fail.
#[test]
fn the_pooling_is_the_one_the_pooling_module_names() {
    for (var, family) in support::FAMILIES {
        let dir = test_model_dir(var);
        assert_eq!(
            support::load_dir(&dir, family).pooling(),
            Pooling::Mean,
            "{var}"
        );
        let scratch = Scratch::copy_of(&dir);
        scratch.write(
            "1_Pooling/config.json",
            &pooling_module(&["pooling_mode_cls_token"], 32),
        );
        assert_eq!(
            support::load_dir(&scratch.0, family).pooling(),
            Pooling::Cls,
            "{var}"
        );
    }
}

/// A pooling module that turns on two modes, or none, or one this build does
/// not pool by, is refused naming the module's path.
#[test]
fn a_pooling_module_with_other_than_one_supported_mode_is_refused() {
    let dir = test_model_dir(BERT);
    for modes in [
        &["pooling_mode_mean_tokens", "pooling_mode_cls_token"][..],
        &[][..],
        &["pooling_mode_max_tokens"][..],
    ] {
        let scratch = Scratch::copy_of(&dir);
        scratch.write("1_Pooling/config.json", &pooling_module(modes, 32));
        let error = model::load(&settings(
            &scratch.0,
            Family::Bert,
            &manifest_digest(&scratch.0),
        ))
        .expect_err("refused")
        .to_string();
        assert!(
            error.contains(
                &scratch
                    .0
                    .join("1_Pooling/config.json")
                    .display()
                    .to_string()
            ),
            "{modes:?}: {error}"
        );
    }
}

/// The pooling module's width must be the encoder's `hidden_size`: a vector
/// of another length would be reported under the wrong `dimensions`.
#[test]
fn a_pooling_width_other_than_the_hidden_size_is_refused_naming_both() {
    let scratch = Scratch::copy_of(&test_model_dir(BERT));
    scratch.write(
        "1_Pooling/config.json",
        &pooling_module(&["pooling_mode_mean_tokens"], 33),
    );
    let error = model::load(&settings(
        &scratch.0,
        Family::Bert,
        &manifest_digest(&scratch.0),
    ))
    .expect_err("refused")
    .to_string();
    assert!(error.contains("33") && error.contains("32"), "{error}");
}

/// THE OPTIONAL FILES ARE IN THE DIGEST WHEN PRESENT (E2, O-R10 (g)): the
/// prompts and the sequence limit change what a vector is, so a model that
/// gained either under the old digest is refused.
#[test]
fn an_optional_file_the_loader_reads_is_in_the_digest() {
    let source = test_model_dir(BERT);
    let before = manifest_digest(&source);
    for (file, contents) in [
        (
            "config_sentence_transformers.json",
            r#"{"prompts": {"query": "query: "}}"#,
        ),
        ("sentence_bert_config.json", r#"{"max_seq_length": 16}"#),
    ] {
        let scratch = Scratch::copy_of(&source);
        scratch.write(file, contents);
        let error = model::load(&settings(&scratch.0, Family::Bert, &before))
            .err()
            .unwrap_or_else(|| panic!("{file} added under the old digest must refuse"))
            .to_string();
        assert!(error.contains(&before), "{file}: {error}");
        support::load_dir(&scratch.0, Family::Bert);
    }
}

/// A sequence limit longer than the encoder's position table is refused: the
/// encoder could not embed a text that long.
#[test]
fn a_sequence_limit_past_the_position_table_is_refused() {
    let scratch = Scratch::copy_of(&test_model_dir(BERT));
    scratch.write("sentence_bert_config.json", r#"{"max_seq_length": 513}"#);
    let error = model::load(&settings(
        &scratch.0,
        Family::Bert,
        &manifest_digest(&scratch.0),
    ))
    .expect_err("refused")
    .to_string();
    assert!(error.contains("513") && error.contains("512"), "{error}");
}

/// O-R10 (h): A SEQUENCE-LIMIT OVERRIDE PAST THE POSITION TABLE IS REFUSED,
/// naming the variable and the chart value an operator edits, not a file.
#[test]
fn a_sequence_limit_override_past_the_position_table_is_refused_naming_the_chart_value() {
    let dir = test_model_dir(BERT);
    let error = model::load(&support::settings_with(
        &dir,
        Family::Bert,
        &manifest_digest(&dir),
        8,
        &[("EMBED_MODEL_MAX_SEQ_LENGTH", "513")],
    ))
    .expect_err("refused")
    .to_string();
    assert!(error.contains("513") && error.contains("512"), "{error}");
    assert!(error.contains("EMBED_MODEL_MAX_SEQ_LENGTH"), "{error}");
    assert!(error.contains("`model.maxSeqLength`"), "{error}");
}

/// THE OVERRIDES IN EFFECT ARE PART OF WHAT THE MODEL IS: none set, none
/// recorded (the cache key and the boot log stay as (g) left them); each set
/// one recorded, so two pods that differ only by an override never share a
/// cache entry.
#[test]
fn the_overrides_in_effect_are_recorded_and_absent_ones_are_not() {
    let dir = test_model_dir(BERT);
    assert_eq!(support::load_dir(&dir, Family::Bert).info().overrides, None);
    let a = support::load_dir_with(&dir, Family::Bert, &[("EMBED_MODEL_QUERY_PROMPT", "")]);
    let b = support::load_dir_with(&dir, Family::Bert, &[("EMBED_MODEL_QUERY_PROMPT", "q: ")]);
    let c = support::load_dir_with(&dir, Family::Bert, &[("EMBED_MODEL_DOCUMENT_PROMPT", "")]);
    let d = support::load_dir_with(&dir, Family::Bert, &[("EMBED_MODEL_MAX_SEQ_LENGTH", "16")]);
    let recorded: Vec<_> = [&a, &b, &c, &d]
        .iter()
        .map(|m| m.info().overrides.clone().expect("an override is recorded"))
        .collect();
    for (i, x) in recorded.iter().enumerate() {
        for y in &recorded[i + 1..] {
            assert_ne!(x, y, "two different overrides record alike");
        }
    }
}

/// THE CHECKPOINT A MODEL REPORTS (`checkpoint_sha256`, ADR-1804): with no
/// override it is the manifest digest, unchanged; with any it is the
/// lowercase hex SHA-256 of `<digest> "\n" <canonical overrides>`, so two pods
/// whose vectors differ never report the same value. The expected value is
/// computed here from that definition, never by the crate.
fn derived_checkpoint(digest: &str, overrides: &str) -> String {
    use sha2::{Digest, Sha256};
    support::hex(&Sha256::digest(format!("{digest}\n{overrides}").as_bytes()))
}

#[test]
fn no_override_reports_the_manifest_digest_as_the_checkpoint() {
    let dir = test_model_dir(BERT);
    let loaded = support::load_dir(&dir, Family::Bert);
    assert_eq!(loaded.info().checkpoint, manifest_digest(&dir));
    assert_eq!(loaded.info().checkpoint, loaded.info().digest);
}

#[test]
fn an_override_reports_the_derived_checkpoint_not_the_digest() {
    let dir = test_model_dir(BERT);
    let digest = manifest_digest(&dir);
    for vars in [
        vec![("EMBED_MODEL_QUERY_PROMPT", "")],
        vec![("EMBED_MODEL_DOCUMENT_PROMPT", "d: ")],
        vec![("EMBED_MODEL_MAX_SEQ_LENGTH", "16")],
        vec![
            ("EMBED_MODEL_QUERY_PROMPT", "q: "),
            ("EMBED_MODEL_MAX_SEQ_LENGTH", "16"),
        ],
    ] {
        let loaded = support::load_dir_with(&dir, Family::Bert, &vars);
        let info = loaded.info();
        assert_ne!(info.checkpoint, digest, "{vars:?}");
        assert_eq!(
            info.digest, digest,
            "{vars:?}: the digest stays the manifest's"
        );
        let overrides = info.overrides.as_deref().expect("recorded");
        assert_eq!(
            info.checkpoint,
            derived_checkpoint(&digest, overrides),
            "{vars:?}"
        );
        assert_eq!(info.checkpoint.len(), 64, "{vars:?}");
        assert!(
            info.checkpoint
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
            "{vars:?}: lowercase hex"
        );
    }
}

#[test]
fn two_different_overrides_report_two_different_checkpoints() {
    let dir = test_model_dir(BERT);
    let variants = [
        vec![("EMBED_MODEL_QUERY_PROMPT", "")],
        vec![("EMBED_MODEL_QUERY_PROMPT", "q: ")],
        vec![("EMBED_MODEL_DOCUMENT_PROMPT", "")],
        vec![("EMBED_MODEL_MAX_SEQ_LENGTH", "16")],
        vec![("EMBED_MODEL_MAX_SEQ_LENGTH", "32")],
    ];
    let checkpoints: Vec<String> = variants
        .iter()
        .map(|v| {
            support::load_dir_with(&dir, Family::Bert, v)
                .info()
                .checkpoint
                .clone()
        })
        .collect();
    for (i, x) in checkpoints.iter().enumerate() {
        for y in &checkpoints[i + 1..] {
            assert_ne!(x, y, "two different overrides report one checkpoint");
        }
    }
}

#[test]
fn the_same_overrides_in_another_order_report_the_same_checkpoint() {
    let dir = test_model_dir(BERT);
    let a = [
        ("EMBED_MODEL_QUERY_PROMPT", "q: "),
        ("EMBED_MODEL_DOCUMENT_PROMPT", "d: "),
        ("EMBED_MODEL_MAX_SEQ_LENGTH", "16"),
    ];
    let mut b = a;
    b.reverse();
    let x = support::load_dir_with(&dir, Family::Bert, &a);
    let y = support::load_dir_with(&dir, Family::Bert, &b);
    assert_eq!(x.info().checkpoint, y.info().checkpoint);
}
