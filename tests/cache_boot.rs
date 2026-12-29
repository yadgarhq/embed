//! E3, at the BINARY: `main` and boot wire the cache they parsed into `Embed`
//! and into the ADR-0523 watch set.
//!
//! Every case in `tests/cache.rs` builds `Embed` in-process, so none of them
//! notices a `main` that parses an enabled cache and then serves a disabled
//! one, or hands `rotate::watch_set` a disabled one. rank's K3 left exactly
//! that gap (yaadgaar 1401); these two cases close it here. The real binary
//! runs through `support::Booted`, the way a pod runs it.
//!
//! **NOT A SKIP.** `YADGAR_TEST_VALKEY` unset is a failure (ADR-0650).

mod support;

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tonic::Request;
use yadgar_cache::{Cache, CacheSettings, KeyBuilder, Kind, Namespace, ValkeyConfig};
use yadgar_embed::pb::yadgar::common::v1::Scope;
use yadgar_embed::pb::yadgar::embed::v1::embed_service_client::EmbedServiceClient;
use yadgar_embed::pb::yadgar::embed::v1::{EmbedKind, EmbedRequest};

use support::{cleartext_env, manifest_digest, test_model_dir, Booted, Scratch, BERT, MARGIN};

fn valkey() -> String {
    let Ok(addr) = std::env::var("YADGAR_TEST_VALKEY") else {
        panic!("YADGAR_TEST_VALKEY is not set: these tests need a plaintext Valkey (host:port)");
    };
    addr
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// `cleartext_env` with each of `overrides` replacing or adding its variable.
fn env(overrides: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
    let mut vars: Vec<_> = cleartext_env()
        .into_iter()
        .filter(|(k, _)| overrides.iter().all(|(o, _)| o != k))
        .collect();
    vars.extend_from_slice(overrides);
    vars
}

/// A loopback port free a moment ago: the boot log names the configured
/// address, not the bound one, so the case picks the port itself.
fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    listener.local_addr().expect("addr").port()
}

/// The `watching` count on the "embed listening" line of a boot with `vars`.
fn watching(vars: &[(&str, &str)]) -> u64 {
    let mut booted = Booted::start(vars);
    let line = booted.wait_for_line("the \"embed listening\" line", MARGIN, |l| {
        l.contains("\"embed listening\"")
    });
    let parsed: serde_json::Value = serde_json::from_str(&line).expect("a JSON log line");
    parsed["fields"]["watching"]
        .as_u64()
        .unwrap_or_else(|| panic!("no watching count: {line}"))
}

/// THE BINARY SERVES FROM THE CACHE IT PARSED. Booted with the cache enabled
/// against the live Valkey, it answers a text seeded under the plan's key with
/// the seeded vector, which no model gives.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_binary_serves_a_seeded_vector_from_the_enabled_cache() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let text = format!("e3boot{nanos}x{} borrow checker", std::process::id());
    let digest = manifest_digest(&test_model_dir(BERT));
    let seeded: Vec<f32> = (0..32).map(|i| 1234.5 + i as f32).collect();

    let seed_vars = [
        ("SEED_CACHE_ENABLED", "1".to_owned()),
        ("SEED_CACHE_TTL_SECONDS", "300".to_owned()),
        ("SEED_CACHE_MAX_ENTRY_BYTES", "4096".to_owned()),
        ("SEED_CACHE_TIMEOUT_MS", "1000".to_owned()),
        ("YADGAR_VALKEY_ADDR", valkey()),
        ("VALKEY_TLS_ENABLED", "0".to_owned()),
    ];
    let lookup = |name: &str| {
        seed_vars
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| v.clone())
    };
    let ns = Namespace::new("embed").expect("ns");
    let key = KeyBuilder::new(&ns, &Kind::new("vector").expect("kind"))
        .part(digest.as_bytes())
        .part(b"query")
        .part(text.as_bytes())
        .finish();
    let seeder = Cache::new(
        ns,
        CacheSettings::from_lookup("SEED", &lookup).expect("settings"),
        ValkeyConfig::from_lookup(&lookup).expect("hop"),
    );
    tokio::time::timeout(Duration::from_secs(10), seeder.ready())
        .await
        .expect("the seeding cache connects");
    let mut payload = 32u32.to_be_bytes().to_vec();
    for v in &seeded {
        payload.extend_from_slice(&v.to_be_bytes());
    }
    payload.push(0);
    assert_eq!(seeder.put(key, payload).await.ok, 1, "the seed landed");

    let port = free_port();
    let vars = env(&[
        ("LISTEN", leak(format!("127.0.0.1:{port}"))),
        ("EMBED_CACHE_ENABLED", "1"),
        ("EMBED_CACHE_TIMEOUT_MS", "400"),
        ("YADGAR_VALKEY_ADDR", leak(valkey())),
        ("VALKEY_TLS_ENABLED", "0"),
    ]);
    let mut booted = Booted::start(&vars);
    booted.wait_until_listening();
    let mut client = EmbedServiceClient::connect(format!("http://127.0.0.1:{port}"))
        .await
        .expect("the booted binary accepts");

    // The binary's warm-up dials in the background; a call before it has a
    // connection is a miss and computes. Retry until the hit, within 10 s.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let mut req = Request::new(EmbedRequest {
            scope: Some(Scope::default()),
            kind: EmbedKind::Query as i32,
            texts: vec![text.clone()],
        });
        req.metadata_mut()
            .insert("grpc-timeout", "5S".parse().expect("metadata"));
        let answer = client.embed(req).await.expect("embeds").into_inner();
        if answer.embeddings[0].values == seeded {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the binary never served the seeded vector: it does not use the cache it parsed"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    booted.terminate();
    let status = booted.wait_for_exit("after SIGTERM", MARGIN);
    assert!(status.success(), "drains and exits zero: {status:?}");
}

/// THE BINARY WATCHES THE FILES ITS CACHE HOP READ. An enabled cache with a
/// password file adds that file to the watch set the boot log counts. (A TLS
/// hop adds its CA, leaf and key the same way, `tests/assembly.rs`.) Nothing
/// listens at the address: the warm-up's dials fail and nothing waits.
#[test]
fn the_binary_watches_the_password_file_of_an_enabled_cache() {
    let scratch = Scratch::empty();
    scratch.write("password", "s3cret\n");
    let password = leak(scratch.0.join("password").display().to_string());

    let disabled = watching(&cleartext_env());
    let enabled = watching(&env(&[
        ("EMBED_CACHE_ENABLED", "1"),
        ("YADGAR_VALKEY_ADDR", "127.0.0.1:1"),
        ("VALKEY_TLS_ENABLED", "0"),
        ("YADGAR_VALKEY_PASSWORD_FILE", password),
    ]));
    assert_eq!(enabled, disabled + 1, "the password file is watched");
}
