//! Boot: the ten variables, the four cache variables (E3), the pool bounds,
//! the family check, the boot log, the empty model directory and the routed
//! `Embed` (E1, E2).
//!
//! Every refusal here is the REAL binary's, run the way a pod runs it
//! (`support::Booted`, in its own mount namespace), so the order in which boot
//! reads its inputs is part of what is tested: a case that expects a refusal
//! naming one variable fails if boot dies on another first.

mod support;

use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;

use support::{cleartext_env, env_with, run_to_exit, Booted, MARGIN};
use yadgar_embed::cache::VectorCache;
use yadgar_embed::infer::Inference;
use yadgar_embed::model::{Family, Settings, MAX_CONCURRENCY, MAX_THREADS};
use yadgar_embed::pb::yadgar::common::v1::Scope;
use yadgar_embed::pb::yadgar::embed::v1::embed_service_client::EmbedServiceClient;
use yadgar_embed::pb::yadgar::embed::v1::{EmbedKind, EmbedRequest};
use yadgar_embed::pool::Pool;
use yadgar_embed::service::Embed;

/// Every variable boot requires, with no compiled-in default (ADR-0569).
const REQUIRED: [&str; 10] = [
    "EMBED_MODEL_DIR",
    "EMBED_MODEL_ID",
    "EMBED_MODEL_FAMILY",
    "EMBED_MODEL_REVISION",
    "EMBED_MODEL_SHA256",
    "EMBED_INFERENCE_THREADS",
    "EMBED_INFERENCE_CONCURRENCY",
    "EMBED_INFERENCE_BATCH_SIZE",
    "LISTEN",
    "METRICS_LISTEN",
];

/// The `Error: ` line of a refused boot.
fn refusal(vars: &[(&str, &str)]) -> String {
    let (status, output) = run_to_exit(vars);
    assert!(!status.success(), "a refused boot exits non-zero: {output}");
    output
        .lines()
        .rfind(|l| l.starts_with("Error: "))
        .unwrap_or_else(|| panic!("no `Error: ` line: {output}"))
        .to_string()
}

#[test]
fn each_required_variable_unset_or_empty_refuses_the_boot_naming_it() {
    for key in REQUIRED {
        for (how, value) in [("unset", None), ("empty", Some(""))] {
            let line = refusal(&env_with(key, value));
            // `starts_with`, not `contains`: LISTEN is a substring of
            // METRICS_LISTEN and of every LISTEN_TLS_* name.
            assert!(
                line.starts_with(&format!("Error: {key} is ")),
                "{key} {how}: {line}"
            );
        }
    }
}

/// The vector cache's four variables (E3), required with no default whether
/// the cache is enabled or not. The library names the variable first, as
/// `<NAME>: <why>`.
#[test]
fn each_cache_variable_unset_refuses_the_boot_naming_it() {
    for key in [
        "EMBED_CACHE_ENABLED",
        "EMBED_CACHE_TTL_SECONDS",
        "EMBED_CACHE_MAX_ENTRY_BYTES",
        "EMBED_CACHE_TIMEOUT_MS",
    ] {
        let line = refusal(&env_with(key, None));
        assert!(
            line.starts_with(&format!("Error: {key}: ")),
            "{key}: {line}"
        );
    }
}

/// An enabled cache with no hop configured is a deployment mistake, refused
/// at boot by name (the cache plan: "Configuration mistake: refuse boot").
#[test]
fn an_enabled_cache_with_no_valkey_address_refuses_the_boot() {
    let line = refusal(&env_with("EMBED_CACHE_ENABLED", Some("1")));
    assert!(line.starts_with("Error: YADGAR_VALKEY_ADDR: "), "{line}");
}

/// An enabled cache whose `maxEntryBytes` cannot hold one vector of the loaded
/// model (the tiny model's 32 dimensions are 133 bytes) refuses the boot by
/// name: otherwise every write would be dropped as too large, silently.
#[test]
fn an_enabled_cache_too_small_for_one_vector_refuses_the_boot() {
    let mut env = env_with("EMBED_CACHE_ENABLED", Some("1"));
    env.retain(|(k, _)| *k != "EMBED_CACHE_MAX_ENTRY_BYTES");
    env.extend([
        ("EMBED_CACHE_MAX_ENTRY_BYTES", "132"),
        ("YADGAR_VALKEY_ADDR", "127.0.0.1:1"),
        ("VALKEY_TLS_ENABLED", "0"),
    ]);
    let line = refusal(&env);
    assert!(
        line.starts_with("Error: EMBED_CACHE_MAX_ENTRY_BYTES: "),
        "{line}"
    );
}

#[test]
fn an_unsupported_family_is_refused_before_any_model_file_is_read() {
    let mut env = env_with("EMBED_MODEL_FAMILY", Some("gpt2"));
    // A directory that does not exist: had boot read a model file first, the
    // refusal would name the path instead of the family.
    env.retain(|(k, _)| *k != "EMBED_MODEL_DIR");
    env.push(("EMBED_MODEL_DIR", "/nonexistent/yadgar-embed-model"));
    let line = refusal(&env);
    for word in ["gpt2", "bert", "modernbert", "EMBED_MODEL_FAMILY"] {
        assert!(line.contains(word), "names {word}: {line}");
    }
    assert!(
        !line.contains("/nonexistent/yadgar-embed-model"),
        "no model file is read before the family is checked: {line}"
    );
}

#[test]
fn a_pool_size_out_of_range_is_refused_naming_the_variable() {
    for (key, value) in [
        ("EMBED_INFERENCE_THREADS", "0"),
        ("EMBED_INFERENCE_CONCURRENCY", "0"),
        ("EMBED_INFERENCE_BATCH_SIZE", "0"),
        ("EMBED_INFERENCE_BATCH_SIZE", "65"),
        ("EMBED_INFERENCE_THREADS", "two"),
    ] {
        let line = refusal(&env_with(key, Some(value)));
        assert!(line.contains(key), "{key}={value}: {line}");
        assert!(
            line.contains(value),
            "{key}={value} names the value: {line}"
        );
    }
}

/// The bounds themselves, at the library seam: 1 and 64 are the sub-batch
/// limits (#1341), and both are accepted.
#[test]
fn the_sub_batch_bounds_are_one_and_sixty_four() {
    for (value, ok) in [("1", true), ("64", true), ("0", false), ("65", false)] {
        let env = env_with("EMBED_INFERENCE_BATCH_SIZE", Some(value));
        let parsed = Settings::from_lookup(|k| {
            env.iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        });
        assert_eq!(parsed.is_ok(), ok, "batch size {value}: {parsed:?}");
    }
}

/// `cleartext_env` pointed at the test encoder `var` names, under `family`.
fn env_for(var: &str, family: &'static str) -> Vec<(&'static str, &'static str)> {
    let dir = support::test_model_dir(var);
    let digest: &'static str = Box::leak(support::manifest_digest(&dir).into_boxed_str());
    let dir: &'static str = Box::leak(dir.display().to_string().into_boxed_str());
    let mut env: Vec<_> = cleartext_env()
        .into_iter()
        .filter(|(k, _)| {
            !matches!(
                *k,
                "EMBED_MODEL_DIR" | "EMBED_MODEL_FAMILY" | "EMBED_MODEL_SHA256"
            )
        })
        .collect();
    env.extend([
        ("EMBED_MODEL_DIR", dir),
        ("EMBED_MODEL_FAMILY", family),
        ("EMBED_MODEL_SHA256", digest),
    ]);
    env
}

/// EACH TINY ENCODER BOOTS THE REAL BINARY THROUGH ITS FAMILY'S ADAPTER, and
/// the boot log names the model id, the family, the revision, the digest and
/// the dimension. Then SIGTERM drains it and it exits 0.
#[test]
fn the_boot_log_names_the_model_id_family_revision_digest_and_dimension() {
    for (var, family) in [(support::BERT, "bert"), (support::MODERNBERT, "modernbert")] {
        let env = env_for(var, family);
        let get = |k: &str| env.iter().find(|(n, _)| *n == k).unwrap().1;
        let mut booted = Booted::start(&env);
        let line = booted.wait_for_line(
            "the \"embed model loaded\" line",
            support::BOOT_DEADLINE,
            |l| l.contains("\"embed model loaded\""),
        );
        booted.wait_until_listening();
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("a JSON log line");
        let fields = &parsed["fields"];
        assert_eq!(fields["model_id"], get("EMBED_MODEL_ID"), "{line}");
        assert_eq!(fields["family"], family, "{line}");
        assert_eq!(fields["revision"], get("EMBED_MODEL_REVISION"), "{line}");
        assert_eq!(fields["digest"], get("EMBED_MODEL_SHA256"), "{line}");
        assert_eq!(fields["dimension"], 32, "{line}");
        // O-R10 (h): no override variable is set, so the prompts and the
        // sequence limit are the model files' and the line says so.
        assert_eq!(fields["overrides"], "none", "{line}");
        booted.terminate();
        let status = booted.wait_for_exit("after SIGTERM", MARGIN);
        assert!(
            status.success(),
            "{family}: drains and exits zero: {status:?}"
        );
    }
}

/// THE MODERNBERT ENCODER UNDER `EMBED_MODEL_FAMILY=bert` REFUSES THE BOOT,
/// naming the family and the model directory.
#[test]
fn a_model_of_another_family_refuses_the_boot_naming_the_family_and_the_directory() {
    let env = env_for(support::MODERNBERT, "bert");
    let dir = env.iter().find(|(k, _)| *k == "EMBED_MODEL_DIR").unwrap().1;
    let line = refusal(&env);
    assert!(line.contains("EMBED_MODEL_FAMILY=bert"), "{line}");
    assert!(line.contains(dir), "names the model directory: {line}");
}

/// `Embed` IS ROUTED TO THE LOADED MODEL: `routes` serves the service `main`
/// builds, and it answers with a vector of the model's dimension (E2).
#[tokio::test]
async fn embed_is_routed_and_answers_with_the_loaded_model() {
    let dir = support::test_model_dir(support::BERT);
    let engine = Arc::new(Inference::new(support::load_dir(&dir, Family::Bert), 8));
    let embed = Embed::new(
        engine,
        Pool::new(2, 1).expect("a pool"),
        Arc::new(VectorCache::disabled()),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_routes(yadgar_embed::service::routes(embed))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let mut client = EmbedServiceClient::connect(format!("http://127.0.0.1:{port}"))
        .await
        .expect("the loopback server accepts");
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        client.embed(EmbedRequest {
            scope: Some(Scope::default()),
            kind: EmbedKind::Query as i32,
            texts: vec!["borrow checker".to_string()],
        }),
    )
    .await
    .expect("answers within 10 s")
    .expect("embeds")
    .into_inner();
    assert_eq!(response.dimensions, 32);
    assert_eq!(response.embeddings[0].values.len(), 32);
    assert_eq!(response.checkpoint_sha256, support::manifest_digest(&dir));
}

/// AN EMPTY MODEL DIRECTORY REFUSES THE REAL BINARY'S BOOT, naming the first
/// missing manifest file, and `Embed` is never served: no "listening" line.
/// An image volume over an artifact containerd cannot unpack mounts empty
/// with no error (O-R10, #1369 variant A2).
#[test]
fn an_empty_model_directory_refuses_the_boot_before_listening() {
    let scratch = support::Scratch::empty();
    let dir: &'static str = Box::leak(scratch.0.display().to_string().into_boxed_str());
    let env = env_with("EMBED_MODEL_DIR", Some(dir));
    let (status, output) = run_to_exit(&env);
    assert!(!status.success(), "{output}");
    let first = scratch.0.join("1_Pooling/config.json");
    assert!(
        output.contains(&first.display().to_string()),
        "names the first missing file: {output}"
    );
    assert!(
        !output.contains("\"embed listening\""),
        "Embed is never served: {output}"
    );
}

/// THE POOL CEILINGS ARE THE CHART SCHEMA'S (#1376 item 4): the binary refuses
/// one past `maximum` for `inferenceThreads` and `inferenceConcurrency`, and
/// accepts the maximum, so the chart can admit nothing the binary refuses.
#[test]
fn the_thread_and_permit_ceilings_are_the_schema_maximums() {
    let schema: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("chart/values.schema.json"),
        )
        .unwrap(),
    )
    .unwrap();
    for (key, var, ceiling) in [
        ("inferenceThreads", "EMBED_INFERENCE_THREADS", MAX_THREADS),
        (
            "inferenceConcurrency",
            "EMBED_INFERENCE_CONCURRENCY",
            MAX_CONCURRENCY,
        ),
    ] {
        assert_eq!(
            schema["properties"][key]["maximum"].as_u64(),
            Some(ceiling as u64),
            "{key}"
        );
        for (value, ok) in [(ceiling, true), (ceiling + 1, false)] {
            let value: &'static str = Box::leak(value.to_string().into_boxed_str());
            let env = env_with(var, Some(value));
            let parsed = Settings::from_lookup(|k| {
                env.iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| v.to_string())
            });
            assert_eq!(parsed.is_ok(), ok, "{var}={value}: {parsed:?}");
        }
    }
}
