//! `Embed` (E2): the vectors, their order and bounds, the sub-batches, the
//! prefix and the call record.
//!
//! **EVERY CASE RUNS ON BOTH TINY RANDOM-WEIGHT ENCODERS** (ADR-1659, ADR-1820),
//! one per family, so the cases assert STRUCTURE, never relevance. Parity with
//! the real model is `examples/parity.rs` (`tests/parity_example.rs`).
//!
//! The handler is called in-process, through the `EmbedService` trait the
//! server routes to: the codec is `tests/serve_tls.rs`'s concern, and calling
//! the trait keeps the telemetry sink on this test's own thread.

mod support;

use std::sync::{Arc, Mutex};

use tonic::{Code, Request};
use yadgar_embed::cache::VectorCache;
use yadgar_embed::infer::Inference;
use yadgar_embed::model::Family;
use yadgar_embed::pb::yadgar::common::v1::Scope;
use yadgar_embed::pb::yadgar::embed::v1::embed_service_server::EmbedService;
use yadgar_embed::pb::yadgar::embed::v1::{EmbedKind, EmbedRequest, EmbedResponse};
use yadgar_embed::pool::Pool;
use yadgar_embed::service::Embed;

use support::{load_dir, test_model_dir, Scratch, FAMILIES};

/// The inference engine for the tiny encoder in `dir`, at sub-batch `batch`.
fn engine_in(dir: &std::path::Path, family: Family, batch: usize) -> Arc<Inference> {
    Arc::new(Inference::new(load_dir(dir, family), batch))
}

/// The engine for the tiny encoder `var` names.
fn engine(var: &str, family: Family, batch: usize) -> Arc<Inference> {
    engine_in(&test_model_dir(var), family, batch)
}

/// The service over `engine`, with two threads and one permit.
fn service(engine: &Arc<Inference>) -> Embed {
    Embed::new(
        engine.clone(),
        Pool::new(2, 1).expect("a pool of 2 threads"),
        Arc::new(VectorCache::disabled()),
    )
}

fn scope() -> Option<Scope> {
    Some(Scope {
        request_id: "req-1".to_string(),
        ..Default::default()
    })
}

fn request(kind: EmbedKind, texts: &[&str]) -> EmbedRequest {
    EmbedRequest {
        scope: scope(),
        kind: kind as i32,
        texts: texts.iter().map(|t| t.to_string()).collect(),
    }
}

async fn call(service: &Embed, request: EmbedRequest) -> Result<EmbedResponse, tonic::Status> {
    service
        .embed(Request::new(request))
        .await
        .map(|r| r.into_inner())
}

async fn embed(service: &Embed, kind: EmbedKind, texts: &[&str]) -> EmbedResponse {
    call(service, request(kind, texts))
        .await
        .unwrap_or_else(|s| panic!("{texts:?} must embed: {s:?}"))
}

/// Cosine similarity, computed in f64.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

/// `n` words, so a text's length in tokens is under the test's control.
fn words(n: usize) -> String {
    vec!["borrow"; n].join(" ")
}

#[tokio::test]
async fn one_text_gives_one_unit_vector_and_the_boot_values() {
    for (var, family) in FAMILIES {
        let engine = engine(var, family, 8);
        let response = embed(&service(&engine), EmbedKind::Query, &["borrow checker"]).await;
        let info = yadgar_embed::infer::Embedder::info(engine.as_ref()).clone();
        assert_eq!(response.embeddings.len(), 1, "{var}");
        let values = &response.embeddings[0].values;
        assert_eq!(values.len(), info.dimension, "{var}");
        assert_eq!(response.dimensions as usize, info.dimension, "{var}");
        let norm = values
            .iter()
            .map(|x| (*x as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() <= 1e-5, "{var}: L2 norm {norm}");
        assert_eq!(response.model, info.id, "{var}");
        assert_eq!(response.checkpoint_sha256, info.checkpoint, "{var}");
        assert_eq!(
            info.checkpoint, info.digest,
            "{var}: no override, the digest"
        );
        assert_eq!(
            response.checkpoint_sha256,
            support::manifest_digest(&test_model_dir(var)),
            "{var}: the boot digest"
        );
    }
}

#[tokio::test]
async fn the_same_request_twice_gives_bit_identical_vectors() {
    for (var, family) in FAMILIES {
        let service = service(&engine(var, family, 8));
        let texts = ["borrow checker", "the python gil", "a"];
        let first = embed(&service, EmbedKind::Document, &texts).await;
        let second = embed(&service, EmbedKind::Document, &texts).await;
        for (a, b) in first.embeddings.iter().zip(&second.embeddings) {
            let a: Vec<u32> = a.values.iter().map(|x| x.to_bits()).collect();
            let b: Vec<u32> = b.values.iter().map(|x| x.to_bits()).collect();
            assert_eq!(a, b, "{var}");
        }
    }
}

/// THE SUB-BATCH (#1341): at most `EMBED_INFERENCE_BATCH_SIZE` texts per
/// forward pass, each padded to its own longest text, and the vectors agree
/// with one 64-text pass.
#[tokio::test]
async fn texts_are_embedded_in_sub_batches_of_at_most_the_batch_size() {
    for (var, family) in FAMILIES {
        let texts: Vec<String> = (1..=64).map(|i| words(1 + (i * 7) % 40)).collect();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();

        let by_8 = engine(var, family, 8);
        let by_64 = engine(var, family, 64);
        let small = embed(&service(&by_8), EmbedKind::Document, &texts[..20]).await;
        assert_eq!(by_8.passes(), 3, "{var}: 20 texts at 8 a pass");
        assert!(by_8.largest_pass() <= 8, "{var}: {}", by_8.largest_pass());
        let whole = embed(&service(&by_64), EmbedKind::Document, &texts[..20]).await;
        assert_eq!(by_64.passes(), 1, "{var}");
        for (i, (a, b)) in small.embeddings.iter().zip(&whole.embeddings).enumerate() {
            let c = cosine(&a.values, &b.values);
            assert!(c >= 1.0 - 1e-6, "{var}: text {i} has cosine {c}");
        }

        let by_8 = engine(var, family, 8);
        embed(&service(&by_8), EmbedKind::Document, &texts).await;
        assert_eq!(by_8.passes(), 8, "{var}: 64 texts at 8 a pass");
        assert_eq!(by_8.largest_pass(), 8, "{var}");
    }
}

#[tokio::test]
async fn embeddings_return_in_request_order() {
    for (var, family) in FAMILIES {
        let service = service(&engine(var, family, 8));
        let together = embed(&service, EmbedKind::Document, &["a", "b", "c"]).await;
        assert_eq!(together.embeddings.len(), 3, "{var}");
        for (i, text) in ["a", "b", "c"].into_iter().enumerate() {
            let alone = embed(&service, EmbedKind::Document, &[text]).await;
            for (j, other) in together.embeddings.iter().enumerate() {
                let c = cosine(&alone.embeddings[0].values, &other.values);
                if i == j {
                    assert!(c >= 1.0 - 1e-6, "{var}: {text} at {i}: {c}");
                } else {
                    assert!(c < 1.0 - 1e-6, "{var}: {text} is not at {j}: {c}");
                }
            }
        }
    }
}

/// Each refusal answers INVALID_ARGUMENT, and no forward pass runs.
#[tokio::test]
async fn a_bad_kind_no_texts_an_empty_text_or_65_texts_is_refused_before_inference() {
    for (var, family) in FAMILIES {
        let engine = engine(var, family, 8);
        let service = service(&engine);
        let many: Vec<String> = (0..65).map(|i| format!("text {i}")).collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        let mut unknown = request(EmbedKind::Query, &["x"]);
        unknown.kind = 7;
        let mut no_scope = request(EmbedKind::Query, &["x"]);
        no_scope.scope = None;
        for (what, bad) in [
            ("UNSPECIFIED", request(EmbedKind::Unspecified, &["x"])),
            ("an unknown kind", unknown),
            ("no texts", request(EmbedKind::Query, &[])),
            ("an empty text", request(EmbedKind::Query, &["x", ""])),
            ("65 texts", request(EmbedKind::Document, &many)),
            ("no Scope", no_scope),
        ] {
            let status = call(&service, bad).await.expect_err(what);
            assert_eq!(status.code(), Code::InvalidArgument, "{var}: {what}");
        }
        assert_eq!(engine.passes(), 0, "{var}: no inference ran");
        embed(&service, EmbedKind::Document, &many[..64]).await;
    }
}

#[tokio::test]
async fn a_text_past_the_sequence_limit_is_marked_truncated() {
    for (var, family) in FAMILIES {
        let service = service(&engine(var, family, 8));
        let long = words(10_000);
        let response = embed(&service, EmbedKind::Document, &[&long, &words(10)]).await;
        assert!(response.embeddings[0].truncated, "{var}: 10,000 words");
        assert!(!response.embeddings[1].truncated, "{var}: 10 words");
    }
}

/// A SHORTER LIMIT FROM `sentence_bert_config.json` (the sentence-transformers
/// `max_seq_length`) IS THE ONE USED: a 40-word text passes 16 tokens.
#[tokio::test]
async fn the_sequence_limit_comes_from_the_model_files() {
    for (var, family) in FAMILIES {
        let scratch = Scratch::copy_of(&test_model_dir(var));
        scratch.write("sentence_bert_config.json", r#"{"max_seq_length": 16}"#);
        let service = service(&engine_in(&scratch.0, family, 8));
        let response = embed(&service, EmbedKind::Document, &[&words(40), &words(5)]).await;
        assert!(response.embeddings[0].truncated, "{var}");
        assert!(!response.embeddings[1].truncated, "{var}");
    }
}

/// THE PREFIX IS THE MODEL'S OWN (O-R10 (g)): `config_sentence_transformers.json`
/// `prompts`, never a table keyed by model id (ADR-1820). With no prompts the
/// kinds embed alike; with a query prompt, `QUERY` of a text is exactly
/// `DOCUMENT` of the prompt and the text.
#[tokio::test]
async fn the_query_prefix_is_the_one_the_model_files_name() {
    for (var, family) in FAMILIES {
        let plain = service(&engine(var, family, 8));
        let query = embed(&plain, EmbedKind::Query, &["borrow checker"]).await;
        let document = embed(&plain, EmbedKind::Document, &["borrow checker"]).await;
        assert_eq!(
            query.embeddings[0].values, document.embeddings[0].values,
            "{var}: no prompts, no prefix"
        );

        let scratch = Scratch::copy_of(&test_model_dir(var));
        scratch.write(
            "config_sentence_transformers.json",
            r#"{"prompts": {"query": "query: "}, "default_prompt_name": null}"#,
        );
        let prefixed = service(&engine_in(&scratch.0, family, 8));
        let query = embed(&prefixed, EmbedKind::Query, &["borrow checker"]).await;
        let document = embed(&prefixed, EmbedKind::Document, &["borrow checker"]).await;
        assert_ne!(
            query.embeddings[0].values, document.embeddings[0].values,
            "{var}: a query prompt makes the kinds differ"
        );
        let spelled = embed(&prefixed, EmbedKind::Document, &["query: borrow checker"]).await;
        assert_eq!(
            query.embeddings[0].values, spelled.embeddings[0].values,
            "{var}: the prefix is the prompt the model's files name"
        );
    }
}

/// The engine for the tiny encoder in `dir`, with the O-R10 (h) overrides set.
fn engine_with(
    dir: &std::path::Path,
    family: Family,
    overrides: &[(&str, &str)],
) -> Arc<Inference> {
    Arc::new(Inference::new(
        support::load_dir_with(dir, family, overrides),
        8,
    ))
}

/// THE CHART-VALUE OVERRIDE WINS OVER THE FILES (O-R10 (h)): the model's files
/// state `query: ` and `passage: `, `model.queryPrompt` states `search: `, so
/// `QUERY` of a text is `DOCUMENT` of nothing but the override and the text.
/// The document prefix was not overridden, so it stays the files' `passage: `.
#[tokio::test]
async fn a_prompt_override_wins_over_the_model_files_and_leaves_the_other_kind_to_them() {
    for (var, family) in FAMILIES {
        let scratch = Scratch::copy_of(&test_model_dir(var));
        scratch.write(
            "config_sentence_transformers.json",
            r#"{"prompts": {"query": "query: ", "passage": "passage: "}}"#,
        );
        let files = service(&engine_in(&scratch.0, family, 8));
        let raw = service(&engine_with(
            &scratch.0,
            family,
            &[
                ("EMBED_MODEL_QUERY_PROMPT", ""),
                ("EMBED_MODEL_DOCUMENT_PROMPT", ""),
            ],
        ));
        let overridden = service(&engine_with(
            &scratch.0,
            family,
            &[("EMBED_MODEL_QUERY_PROMPT", "search: ")],
        ));

        let query = embed(&overridden, EmbedKind::Query, &["borrow checker"]).await;
        let spelled = embed(&raw, EmbedKind::Document, &["search: borrow checker"]).await;
        assert_eq!(
            query.embeddings[0].values, spelled.embeddings[0].values,
            "{var}: the query prefix is the override"
        );
        let files_query = embed(&files, EmbedKind::Query, &["borrow checker"]).await;
        assert_ne!(
            query.embeddings[0].values, files_query.embeddings[0].values,
            "{var}: the override changed the query vector"
        );

        let document = embed(&overridden, EmbedKind::Document, &["borrow checker"]).await;
        let files_document = embed(&files, EmbedKind::Document, &["borrow checker"]).await;
        assert_eq!(
            document.embeddings[0].values, files_document.embeddings[0].values,
            "{var}: the document prefix is still the files' `passage: `"
        );
    }
}

/// AN EMPTY OVERRIDE IS AN OVERRIDE, NOT "UNSET": it strips the prefix the
/// files state, so `QUERY` and `DOCUMENT` of a text embed alike again.
#[tokio::test]
async fn an_empty_prompt_override_strips_the_prefix_the_files_state() {
    for (var, family) in FAMILIES {
        let scratch = Scratch::copy_of(&test_model_dir(var));
        scratch.write(
            "config_sentence_transformers.json",
            r#"{"prompts": {"query": "query: "}}"#,
        );
        let stripped = service(&engine_with(
            &scratch.0,
            family,
            &[("EMBED_MODEL_QUERY_PROMPT", "")],
        ));
        let query = embed(&stripped, EmbedKind::Query, &["borrow checker"]).await;
        let document = embed(&stripped, EmbedKind::Document, &["borrow checker"]).await;
        assert_eq!(
            query.embeddings[0].values, document.embeddings[0].values,
            "{var}: an empty override leaves no query prefix"
        );
    }
}

/// THE SEQUENCE-LIMIT OVERRIDE WINS OVER `sentence_bert_config.json`, longer
/// or shorter: the files say 16, the override 64, so 40 words are whole; with
/// no file and an override of 16, the same 40 words are truncated.
#[tokio::test]
async fn a_sequence_limit_override_wins_over_the_model_files() {
    for (var, family) in FAMILIES {
        let scratch = Scratch::copy_of(&test_model_dir(var));
        scratch.write("sentence_bert_config.json", r#"{"max_seq_length": 16}"#);
        let longer = service(&engine_with(
            &scratch.0,
            family,
            &[("EMBED_MODEL_MAX_SEQ_LENGTH", "64")],
        ));
        let response = embed(&longer, EmbedKind::Document, &[&words(40)]).await;
        assert!(
            !response.embeddings[0].truncated,
            "{var}: 64 beats the files' 16"
        );

        let shorter = service(&engine_with(
            &test_model_dir(var),
            family,
            &[("EMBED_MODEL_MAX_SEQ_LENGTH", "16")],
        ));
        let response = embed(&shorter, EmbedKind::Document, &[&words(40), &words(5)]).await;
        assert!(
            response.embeddings[0].truncated,
            "{var}: 16 beats the position table"
        );
        assert!(!response.embeddings[1].truncated, "{var}");
    }
}

/// A sink that keeps every record line.
#[derive(Default)]
struct Lines(Mutex<Vec<String>>);

impl yadgar_telemetry::record::Sink for Lines {
    fn write_record(&self, line: &str) -> std::io::Result<()> {
        self.0.lock().unwrap().push(line.to_string());
        Ok(())
    }
}

/// THE CALL RECORD CARRIES `request_id::capped` OF A 300-CHARACTER ID, from
/// the shared telemetry crate: there is no local copy of `capped`.
#[tokio::test(flavor = "current_thread")]
async fn the_call_record_carries_the_capped_request_id() {
    let service = service(&engine(support::BERT, Family::Bert, 8));
    let long = "r".repeat(300);
    let lines = Arc::new(Lines::default());
    let _guard = yadgar_telemetry::record::set_sink(lines.clone());
    let mut req = request(EmbedKind::Query, &["borrow checker"]);
    req.scope = Some(Scope {
        request_id: long.clone(),
        ..Default::default()
    });
    call(&service, req).await.expect("embeds");
    let lines = lines.0.lock().unwrap();
    let record: serde_json::Value =
        serde_json::from_str(lines.last().expect("one call record")).unwrap();
    assert_eq!(
        record["request_id"],
        yadgar_telemetry::request_id::capped(&long).as_ref(),
        "{record}"
    );
    assert_eq!(record["service"], "embed", "{record}");
    assert_eq!(record["outcome"], "OK", "{record}");
}

/// THE ANSWER REPORTS THE MODEL'S CHECKPOINT (ADR-1804): the manifest digest
/// with no override, and a different value once one is set, because the
/// vectors differ while the digest does not.
#[tokio::test]
async fn the_answer_reports_the_checkpoint_the_overrides_make() {
    for (var, family) in FAMILIES {
        let dir = test_model_dir(var);
        let plain = embed(
            &service(&engine(var, family, 8)),
            EmbedKind::Document,
            &["a"],
        )
        .await;
        assert_eq!(
            plain.checkpoint_sha256,
            support::manifest_digest(&dir),
            "{var}"
        );
        let over = engine_with(&dir, family, &[("EMBED_MODEL_QUERY_PROMPT", "q: ")]);
        let answer = embed(&service(&over), EmbedKind::Document, &["a"]).await;
        assert_eq!(
            answer.checkpoint_sha256,
            yadgar_embed::infer::Embedder::info(over.as_ref()).checkpoint,
            "{var}"
        );
        assert_ne!(answer.checkpoint_sha256, plain.checkpoint_sha256, "{var}");
    }
}
