//! E3: the D17 compute cache, against a LIVE Valkey (as gateway's, rank's and
//! yadgar-cache's suites run), on both tiny models.
//!
//! **NOT A SKIP.** `YADGAR_TEST_VALKEY` (`host:port`, plaintext) is set by the
//! shared CI workflow; unset is a failure, because a cache test that cannot
//! reach a server has measured nothing (ADR-0650).
//!
//! **THE EXPECTATIONS ARE BUILT OUTSIDE THE CRATE.** A key is built here with
//! the library's `KeyBuilder` from the plan's parts (the checkpoint digest, the
//! kind as its ASCII word, the text), and a seeded entry is a payload encoded
//! here from the format `src/cache.rs` pins. A crate that keyed or encoded
//! anything else would miss every seeded entry, and the cases below would go
//! red.
//!
//! **EVERY RUN WRITES FRESH TEXT.** Each text carries a nonce, so a rerun
//! against the same server never finds an earlier run's entry.

mod support;

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use redis::AsyncCommands;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tonic::{Code, Request};

use support::{load_dir, test_model_dir, BERT, FAMILIES, MODERNBERT};
use yadgar_cache::{Cache, CacheSettings, Key, KeyBuilder, Kind, Namespace, ValkeyConfig};
use yadgar_embed::cache::VectorCache;
use yadgar_embed::infer::{Embedded, Embedder, InferError, Inference, Kind as EmbedderKind};
use yadgar_embed::model::{Family, ModelInfo};
use yadgar_embed::pb::yadgar::common::v1::Scope;
use yadgar_embed::pb::yadgar::embed::v1::embed_service_server::EmbedService;
use yadgar_embed::pb::yadgar::embed::v1::{EmbedKind, EmbedRequest, EmbedResponse};
use yadgar_embed::pool::Pool;
use yadgar_embed::service::Embed;

/// The live test Valkey.
fn valkey() -> String {
    let Ok(addr) = std::env::var("YADGAR_TEST_VALKEY") else {
        panic!("YADGAR_TEST_VALKEY is not set: these tests need a plaintext Valkey (host:port)");
    };
    addr
}

/// `chart/values.yaml`'s `cache.ttlSeconds`: the TTL every entry must carry.
fn chart_ttl_seconds() -> u64 {
    let values = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("chart/values.yaml"),
    )
    .expect("chart/values.yaml");
    let mut in_cache = false;
    for line in values.lines() {
        if !line.starts_with(' ') && !line.starts_with('#') && !line.is_empty() {
            in_cache = line.trim_end() == "cache:";
            continue;
        }
        if let Some(value) = in_cache
            .then(|| line.strip_prefix("  ttlSeconds:"))
            .flatten()
        {
            return value
                .trim()
                .parse()
                .expect("cache.ttlSeconds is an integer");
        }
    }
    panic!("chart/values.yaml has no cache.ttlSeconds");
}

/// Text no earlier run wrote.
fn nonce() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    format!(
        "e3nonce{nanos}x{}x{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::SeqCst)
    )
}

/// The `EMBED_CACHE_*` and hop variables of an enabled plaintext cache.
fn enabled_vars(addr: &str, timeout_ms: u64) -> HashMap<String, String> {
    [
        ("EMBED_CACHE_ENABLED", "1".to_owned()),
        ("EMBED_CACHE_TTL_SECONDS", chart_ttl_seconds().to_string()),
        ("EMBED_CACHE_MAX_ENTRY_BYTES", "4096".to_owned()),
        ("EMBED_CACHE_TIMEOUT_MS", timeout_ms.to_string()),
        ("YADGAR_VALKEY_ADDR", addr.to_owned()),
        ("VALKEY_TLS_ENABLED", "0".to_owned()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect()
}

/// An enabled cache to `addr`, not waited on.
fn cache_to(addr: &str, timeout_ms: u64) -> Arc<VectorCache> {
    let vars = enabled_vars(addr, timeout_ms);
    Arc::new(VectorCache::from_lookup(&|name| vars.get(name).cloned()).expect("cache settings"))
}

/// An enabled cache to the live Valkey, connected.
async fn live(timeout_ms: u64) -> Arc<VectorCache> {
    let cache = cache_to(&valkey(), timeout_ms);
    tokio::time::timeout(Duration::from_secs(10), cache.ready())
        .await
        .expect("the vector cache connects to the test Valkey within 10 s");
    cache
}

/// A direct connection, for checks behind the library's back.
async fn raw() -> redis::aio::MultiplexedConnection {
    redis::Client::open(format!("redis://{}", valkey()))
        .expect("client")
        .get_multiplexed_async_connection()
        .await
        .expect("connect to the test Valkey")
}

/// The kind's key word, as the plan names it, written here and not taken
/// from the crate.
fn word(kind: EmbedKind) -> &'static str {
    match kind {
        EmbedKind::Query => "query",
        EmbedKind::Document => "document",
        EmbedKind::Unspecified => panic!("no key for UNSPECIFIED"),
    }
}

/// The key the plan defines for a text, built here from the library alone.
fn plan_key(digest: &str, kind: EmbedKind, text: &str) -> Key {
    KeyBuilder::new(
        &Namespace::new("embed").expect("ns"),
        &Kind::new("vector").expect("kind"),
    )
    .part(digest.as_bytes())
    .part(word(kind).as_bytes())
    .part(text.as_bytes())
    .finish()
}

/// A payload in the format `src/cache.rs` pins: the dimension as a
/// big-endian `u32`, each value big-endian, then the `truncated` byte.
fn payload(values: &[f32], truncated: bool) -> Vec<u8> {
    let mut bytes = u32::try_from(values.len())
        .expect("dim")
        .to_be_bytes()
        .to_vec();
    for v in values {
        bytes.extend_from_slice(&v.to_be_bytes());
    }
    bytes.push(u8::from(truncated));
    bytes
}

/// A vector no model gives: `dim` values counting up from `start`.
fn sentinel(start: f32, dim: usize) -> Vec<f32> {
    (0..dim).map(|i| start + i as f32).collect()
}

/// Writes `payload` under `key` through the library, as another replica of
/// `embed` would, and waits for it to land.
async fn seed(key: &Key, payload: Vec<u8>) {
    let vars: HashMap<&str, String> = [
        ("SEED_CACHE_ENABLED", "1".to_owned()),
        ("SEED_CACHE_TTL_SECONDS", "300".to_owned()),
        ("SEED_CACHE_MAX_ENTRY_BYTES", "4096".to_owned()),
        ("SEED_CACHE_TIMEOUT_MS", "1000".to_owned()),
        ("YADGAR_VALKEY_ADDR", valkey()),
        ("VALKEY_TLS_ENABLED", "0".to_owned()),
    ]
    .into_iter()
    .collect();
    let lookup = |name: &str| vars.get(name).cloned();
    let cache = Cache::new(
        Namespace::new("embed").expect("ns"),
        CacheSettings::from_lookup("SEED", &lookup).expect("settings"),
        ValkeyConfig::from_lookup(&lookup).expect("hop"),
    );
    tokio::time::timeout(Duration::from_secs(10), cache.ready())
        .await
        .expect("the seeding cache connects");
    let outcome = cache.put(key.clone(), payload).await;
    assert_eq!(outcome.ok, 1, "the seed landed: {outcome:?}");
}

/// The stored value of `key`, once it exists: `embed`'s writes are spawned,
/// not awaited.
async fn landed(key: &Key) -> Vec<u8> {
    let mut conn = raw().await;
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let value: Option<Vec<u8>> = conn.get(key.as_str()).await.expect("GET");
        if let Some(value) = value {
            return value;
        }
        assert!(
            Instant::now() < deadline,
            "embed's write did not land in 5 s"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The real engine on the tiny model `var` names, at sub-batch `batch`.
fn engine(var: &str, family: Family, batch: usize) -> Arc<Inference> {
    Arc::new(Inference::new(
        load_dir(&test_model_dir(var), family),
        batch,
    ))
}

/// `Embed` over `embedder`, with two threads, one permit and `cache`.
fn service(embedder: Arc<dyn Embedder>, cache: Arc<VectorCache>) -> Embed {
    Embed::new(embedder, Pool::new(2, 1).expect("a pool"), cache)
}

/// `Embed` over `engine` with no cache: the reference answer.
fn uncached(engine: &Arc<Inference>) -> Embed {
    service(engine.clone(), Arc::new(VectorCache::disabled()))
}

fn request(kind: EmbedKind, texts: &[String]) -> EmbedRequest {
    EmbedRequest {
        scope: Some(Scope {
            request_id: "req-e3".to_owned(),
            ..Default::default()
        }),
        kind: kind as i32,
        texts: texts.to_vec(),
    }
}

async fn call(embed: &Embed, req: EmbedRequest) -> EmbedResponse {
    embed
        .embed(Request::new(req))
        .await
        .unwrap_or_else(|s| panic!("Embed failed: {s:?}"))
        .into_inner()
}

/// Each vector's bits and truncation, in order.
fn bits(answer: &EmbedResponse) -> Vec<(Vec<u32>, bool)> {
    answer
        .embeddings
        .iter()
        .map(|e| (e.values.iter().map(|v| v.to_bits()).collect(), e.truncated))
        .collect()
}

/// `n` texts, each carrying this run's nonce.
fn fresh(n: usize) -> Vec<String> {
    let nonce = nonce();
    (0..n)
        .map(|i| format!("{nonce} text {i} about borrow checkers"))
        .collect()
}

fn dim(engine: &Inference) -> usize {
    engine.info().dimension
}

fn digest(engine: &Inference) -> String {
    engine.info().digest.clone()
}

/// The criterion: a cache hit for `(checkpoint, kind, text)` returns the
/// vector, and no inference runs for that text.
///
/// The seeded vector is one no model gave (unit-free, counting up from
/// 1234.5, truncated), written under the plan's key: only a crate that READ
/// that key can answer it.
#[tokio::test]
async fn a_cached_text_returns_its_vector_and_runs_no_inference() {
    for (var, family) in FAMILIES {
        let engine = engine(var, family, 8);
        let embed = service(engine.clone(), live(1_000).await);
        let texts = fresh(1);
        let seeded = sentinel(1234.5, dim(&engine));
        seed(
            &plan_key(&digest(&engine), EmbedKind::Query, &texts[0]),
            payload(&seeded, true),
        )
        .await;

        let before = engine.passes();
        let answer = call(&embed, request(EmbedKind::Query, &texts)).await;

        assert_eq!(answer.embeddings.len(), 1, "{family}");
        assert_eq!(
            answer.embeddings[0].values, seeded,
            "{family}: the cached vector"
        );
        assert!(answer.embeddings[0].truncated, "{family}: the cached flag");
        assert_eq!(answer.dimensions as usize, dim(&engine), "{family}");
        assert_eq!(engine.passes(), before, "{family}: no inference ran");
    }
}

/// The criterion: 10 texts with 4 cached, inference runs for exactly 6.
///
/// Sub-batches of ONE text, so each forward pass is one text and the pass
/// count is the text count. The answer is bit-identical to a cache-less
/// `embed`'s, so a hit merged into the wrong text's place is red too.
#[tokio::test]
async fn ten_texts_with_four_cached_run_inference_for_exactly_six() {
    for (var, family) in FAMILIES {
        let texts = fresh(10);
        let reference = call(
            &uncached(&engine(var, family, 1)),
            request(EmbedKind::Document, &texts),
        )
        .await;

        let engine = engine(var, family, 1);
        let embed = service(engine.clone(), live(1_000).await);
        let cached = &texts[3..7];
        call(&embed, request(EmbedKind::Document, cached)).await;
        for text in cached {
            landed(&plan_key(&digest(&engine), EmbedKind::Document, text)).await;
        }

        let before = engine.passes();
        let answer = call(&embed, request(EmbedKind::Document, &texts)).await;
        assert_eq!(engine.passes() - before, 6, "{family}: 6 texts inferred");
        assert_eq!(bits(&answer), bits(&reference), "{family}: the same answer");
    }
}

/// The criterion: a new model digest reads no entry written under the old one.
///
/// The two tiny models have different checkpoint digests and the same
/// dimension, so only the digest tells their entries apart. An entry seeded
/// under BERT's is served to BERT (the control: the seed is readable) and not
/// to ModernBERT, which runs inference for the text instead.
#[tokio::test]
async fn a_new_model_digest_reads_no_entry_written_under_the_old_one() {
    let cache = live(1_000).await;
    let bert = engine(BERT, Family::Bert, 8);
    let modern = engine(MODERNBERT, Family::ModernBert, 8);
    assert_ne!(digest(&bert), digest(&modern));
    assert_eq!(
        dim(&bert),
        dim(&modern),
        "the shape check cannot tell them apart"
    );

    let texts = fresh(1);
    let seeded = sentinel(1234.5, dim(&bert));
    seed(
        &plan_key(&digest(&bert), EmbedKind::Query, &texts[0]),
        payload(&seeded, false),
    )
    .await;

    let served = call(
        &service(bert.clone(), Arc::clone(&cache)),
        request(EmbedKind::Query, &texts),
    )
    .await;
    assert_eq!(
        served.embeddings[0].values, seeded,
        "the control: BERT reads its entry"
    );

    let before = modern.passes();
    let answer = call(
        &service(modern.clone(), cache),
        request(EmbedKind::Query, &texts),
    )
    .await;
    assert_ne!(
        answer.embeddings[0].values, seeded,
        "an old digest's entry was served"
    );
    assert_eq!(
        modern.passes() - before,
        1,
        "the new model computed the text"
    );
}

/// O-R10 (h): AN OVERRIDE IS A KEY PART. A chart-value override changes the
/// vectors without changing the checkpoint digest, so during a roll that adds
/// one, old and new pods share Valkey with the same digest. An entry seeded
/// under the plain key (no override) is served to the engine with none (the
/// control) and not to the same model under `model.queryPrompt`, which
/// computes the text.
#[tokio::test]
async fn an_override_reads_no_entry_written_without_it() {
    let cache = live(1_000).await;
    let dir = test_model_dir(BERT);
    let plain = engine(BERT, Family::Bert, 8);
    let overridden = Arc::new(Inference::new(
        support::load_dir_with(&dir, Family::Bert, &[("EMBED_MODEL_QUERY_PROMPT", "q: ")]),
        8,
    ));
    assert_eq!(digest(&plain), digest(&overridden), "one checkpoint");

    let texts = fresh(1);
    let seeded = sentinel(4321.5, dim(&plain));
    seed(
        &plan_key(&digest(&plain), EmbedKind::Query, &texts[0]),
        payload(&seeded, false),
    )
    .await;

    let served = call(
        &service(plain.clone(), Arc::clone(&cache)),
        request(EmbedKind::Query, &texts),
    )
    .await;
    assert_eq!(
        served.embeddings[0].values, seeded,
        "the control: no override reads the plain entry"
    );

    let before = overridden.passes();
    let answer = call(
        &service(overridden.clone(), cache),
        request(EmbedKind::Query, &texts),
    )
    .await;
    assert_ne!(
        answer.embeddings[0].values, seeded,
        "an entry written without the override was served under it"
    );
    assert_eq!(
        overridden.passes() - before,
        1,
        "the overridden model computed the text"
    );
}

/// THE KIND IS A KEY PART. The kind picks the model's prefix, so a text
/// embedded as a document is another vector than the same text as a query.
/// An entry seeded as DOCUMENT is served to a DOCUMENT call (the control) and
/// not to a QUERY call for the same text, which computes.
#[tokio::test]
async fn an_entry_of_one_kind_is_not_served_to_the_other() {
    for (var, family) in FAMILIES {
        let engine = engine(var, family, 8);
        let embed = service(engine.clone(), live(1_000).await);
        let texts = fresh(1);
        let seeded = sentinel(4321.5, dim(&engine));
        seed(
            &plan_key(&digest(&engine), EmbedKind::Document, &texts[0]),
            payload(&seeded, false),
        )
        .await;

        let as_document = call(&embed, request(EmbedKind::Document, &texts)).await;
        assert_eq!(
            as_document.embeddings[0].values, seeded,
            "{family}: the control"
        );

        let reference = call(&uncached(&engine), request(EmbedKind::Query, &texts)).await;
        let before = engine.passes();
        let as_query = call(&embed, request(EmbedKind::Query, &texts)).await;
        assert_eq!(engine.passes() - before, 1, "{family}: the query computed");
        assert_eq!(
            bits(&as_query),
            bits(&reference),
            "{family}: the query's own vector"
        );
    }
}

/// A STORED VALUE OF ANOTHER SHAPE IS A MISS, AND IS OVERWRITTEN. An entry
/// under the right key whose dimension is not the model's is computed, and
/// the computed vector replaces it in the cache.
#[tokio::test]
async fn an_entry_of_another_dimension_is_computed_and_overwritten() {
    let engine = engine(BERT, Family::Bert, 8);
    let embed = service(engine.clone(), live(1_000).await);
    let texts = fresh(1);
    let key = plan_key(&digest(&engine), EmbedKind::Query, &texts[0]);
    let wrong = payload(&sentinel(1.0, dim(&engine) + 1), false);
    seed(&key, wrong.clone()).await;

    let reference = call(&uncached(&engine), request(EmbedKind::Query, &texts)).await;
    let before = engine.passes();
    let answer = call(&embed, request(EmbedKind::Query, &texts)).await;
    assert_eq!(engine.passes() - before, 1, "the text was computed");
    assert_eq!(bits(&answer), bits(&reference), "the computed vector");

    let mut conn = raw().await;
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let stored: Vec<u8> = conn.get(key.as_str()).await.expect("GET");
        // The library's envelope: a version byte and an empty epoch first.
        if stored.get(2..) == Some(&payload(&answer.embeddings[0].values, false)[..]) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the bad entry was not overwritten"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The criterion: with Valkey unreachable, `Embed` answers with computed
/// vectors and does not fail. (The warning cadence is `tests/cache_logs.rs`,
/// which owns its binary's log capture.)
#[tokio::test]
async fn an_unreachable_valkey_computes_every_text_and_never_fails() {
    let closed = closed_port();
    for (var, family) in FAMILIES {
        let texts = fresh(5);
        let reference = call(
            &uncached(&engine(var, family, 1)),
            request(EmbedKind::Query, &texts),
        )
        .await;
        let engine = engine(var, family, 1);
        let embed = service(engine.clone(), cache_to(&closed, 25));
        for _ in 0..3 {
            let before = engine.passes();
            let answer = call(&embed, request(EmbedKind::Query, &texts)).await;
            assert_eq!(bits(&answer), bits(&reference), "{family}: computed");
            assert_eq!(engine.passes() - before, 5, "{family}: every text inferred");
        }
    }
}

/// The criterion: an entry's key holds no text in clear (a SHA-256 only), and
/// its TTL is the chart value.
#[tokio::test]
async fn an_entry_key_is_a_hash_only_and_its_ttl_is_the_chart_value() {
    let nonce = nonce();
    let texts = vec![format!("{nonce} borrow checker")];
    let engine = engine(BERT, Family::Bert, 8);
    let embed = service(engine.clone(), live(1_000).await);
    call(&embed, request(EmbedKind::Query, &texts)).await;
    let key = plan_key(&digest(&engine), EmbedKind::Query, &texts[0]);
    let value = landed(&key).await;

    let name = key.as_str();
    let hash = name
        .strip_prefix("yc1:embed:vector:")
        .unwrap_or_else(|| panic!("{name}: not in the embed/vector keyspace"));
    assert!(
        hash.len() == 64 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "{name}: not a SHA-256 in hex"
    );

    let mut conn = raw().await;
    let mut cursor: u64 = 0;
    let mut clear = Vec::new();
    loop {
        let (next, found): (u64, Vec<String>) = redis::cmd("SCAN")
            .arg(cursor)
            .arg("MATCH")
            .arg(format!("*{nonce}*"))
            .arg("COUNT")
            .arg(1000)
            .query_async(&mut conn)
            .await
            .expect("SCAN");
        clear.extend(found);
        if next == 0 {
            break;
        }
        cursor = next;
    }
    assert!(
        clear.is_empty(),
        "keys holding the text in clear: {clear:?}"
    );
    assert!(
        !value.windows(nonce.len()).any(|w| w == nonce.as_bytes()),
        "the stored value holds the text"
    );

    let ttl_ms: i64 = conn.pttl(name).await.expect("PTTL");
    let chart_ms = i64::try_from(chart_ttl_seconds() * 1000).expect("fits");
    assert!(
        ttl_ms > chart_ms - 10_000 && ttl_ms <= chart_ms,
        "PTTL {ttl_ms} ms, the chart's TTL is {chart_ms} ms"
    );
}

/// A disabled cache dials nothing: the listener its
/// address names accepts no connection, and every text is computed.
#[tokio::test]
async fn a_disabled_cache_dials_nothing_and_computes() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let mut vars = enabled_vars(&listener.local_addr().expect("addr").to_string(), 25);
    vars.insert("EMBED_CACHE_ENABLED".to_owned(), "0".to_owned());
    let cache = VectorCache::from_lookup(&|name| vars.get(name).cloned()).expect("disabled");
    assert!(!cache.enabled());

    let engine = engine(BERT, Family::Bert, 1);
    let embed = service(engine.clone(), Arc::new(cache));
    let texts = fresh(3);
    let before = engine.passes();
    call(&embed, request(EmbedKind::Query, &texts)).await;
    call(&embed, request(EmbedKind::Query, &texts)).await;
    assert_eq!(
        engine.passes() - before,
        6,
        "nothing was served from a cache"
    );
    let accepted = tokio::time::timeout(Duration::from_millis(300), listener.accept()).await;
    assert!(accepted.is_err(), "a disabled cache dialled its address");
}

/// A port nothing listens on.
fn closed_port() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr").to_string();
    drop(listener);
    addr
}

/// A relay in front of the test Valkey that can stop answering: from
/// [`Relay::stall`] on, it swallows every reply Valkey sends, as a half-open
/// peer does. It counts the `MGET`s the client sends.
struct Relay {
    addr: SocketAddr,
    flags: Flags,
}

#[derive(Clone, Default)]
struct Flags {
    stalled: Arc<AtomicBool>,
    mgets: Arc<AtomicUsize>,
    /// Armed: from the first `SET` the client sends on, every reply is
    /// swallowed. Reads before it (the `MGET`) are answered as usual.
    writes_armed: Arc<AtomicBool>,
    /// A `SET` was seen while armed.
    write_seen: Arc<AtomicBool>,
}

impl Relay {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let flags = Flags::default();
        let shared = flags.clone();
        tokio::spawn(async move {
            while let Ok((client, _)) = listener.accept().await {
                let upstream = TcpStream::connect(valkey()).await.expect("upstream");
                tokio::spawn(relay(client, upstream, shared.clone()));
            }
        });
        Self { addr, flags }
    }

    /// An enabled cache through this relay, connected.
    async fn cache(&self, timeout_ms: u64) -> Arc<VectorCache> {
        let cache = cache_to(&self.addr.to_string(), timeout_ms);
        tokio::time::timeout(Duration::from_secs(10), cache.ready())
            .await
            .expect("the cache connects through the relay");
        cache
    }

    /// From the next `SET` on, swallow every reply: a write that never
    /// completes, behind a read that does.
    fn swallow_writes(&self) {
        self.flags.writes_armed.store(true, Ordering::SeqCst);
    }

    fn write_seen(&self) -> bool {
        self.flags.write_seen.load(Ordering::SeqCst)
    }

    fn stall(&self) {
        self.flags.stalled.store(true, Ordering::SeqCst);
    }

    fn mgets(&self) -> usize {
        self.flags.mgets.load(Ordering::SeqCst)
    }
}

async fn relay(client: TcpStream, upstream: TcpStream, flags: Flags) {
    let (mut client_read, mut client_write) = client.into_split();
    let (mut up_read, mut up_write) = upstream.into_split();
    let Flags {
        stalled,
        mgets,
        writes_armed,
        write_seen,
    } = flags;
    let swallowing = Arc::clone(&stalled);
    let up = async move {
        let mut buf = vec![0u8; 64 * 1024];
        while let Ok(n @ 1..) = client_read.read(&mut buf).await {
            let chunk = &buf[..n];
            let found = chunk.windows(4).filter(|w| w == b"MGET").count();
            mgets.fetch_add(found, Ordering::SeqCst);
            // `$3\r\nSET\r\n`: the command name, never a substring of a key.
            if writes_armed.load(Ordering::SeqCst) && chunk.windows(7).any(|w| w == b"\r\nSET\r\n")
            {
                write_seen.store(true, Ordering::SeqCst);
                // Before the SET goes on: its reply must not get through.
                swallowing.store(true, Ordering::SeqCst);
            }
            if up_write.write_all(chunk).await.is_err() {
                break;
            }
        }
    };
    let down = async move {
        let mut buf = vec![0u8; 64 * 1024];
        while let Ok(n @ 1..) = up_read.read(&mut buf).await {
            if stalled.load(Ordering::SeqCst) {
                continue;
            }
            if client_write.write_all(&buf[..n]).await.is_err() {
                break;
            }
        }
    };
    tokio::join!(up, down);
}

/// A call with NO deadline stays bounded when Valkey stops answering (#1392):
/// the read is cut at the cache timeout, the texts are computed, and the call
/// answers. The cut read STOPPED: it sent one `MGET` and no other after the
/// answer, so nothing kept waiting on, or retrying, the stalled hop.
#[tokio::test]
async fn a_call_with_no_deadline_is_bounded_by_the_cache_timeout_when_valkey_stalls() {
    const TIMEOUT_MS: u64 = 300;
    let relay = Relay::start().await;
    let engine = engine(BERT, Family::Bert, 8);
    let texts = fresh(4);
    let reference = call(&uncached(&engine), request(EmbedKind::Query, &texts)).await;
    let embed = service(engine.clone(), relay.cache(TIMEOUT_MS).await);

    relay.stall();
    let sent = relay.mgets();
    let started = Instant::now();
    let answer = tokio::time::timeout(
        Duration::from_secs(10),
        call(&embed, request(EmbedKind::Query, &texts)),
    )
    .await
    .expect("a call with no deadline answered within 10 s with Valkey stalled");
    let took = started.elapsed();

    assert_eq!(bits(&answer), bits(&reference), "the texts were computed");
    assert!(
        took >= Duration::from_millis(TIMEOUT_MS / 2),
        "{took:?}: the call never waited on the stalled read, so it measured nothing"
    );
    assert!(
        took < Duration::from_millis(TIMEOUT_MS) + Duration::from_secs(3),
        "{took:?}: the read was not cut at the cache timeout"
    );
    assert_eq!(relay.mgets() - sent, 1, "one read was sent");
    tokio::time::sleep(Duration::from_millis(3 * TIMEOUT_MS)).await;
    assert_eq!(
        relay.mgets() - sent,
        1,
        "the cut read stopped: nothing retried it"
    );
}

/// The real engine behind a gate: while the gate is shut, a call that reached
/// it holds its thread, and so the one permit.
struct Gated {
    inner: Arc<Inference>,
    shut: AtomicBool,
    calls: AtomicUsize,
}

impl Embedder for Gated {
    fn info(&self) -> &ModelInfo {
        self.inner.info()
    }

    fn embed(&self, kind: EmbedderKind, texts: &[String]) -> Result<Vec<Embedded>, InferError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let until = Instant::now() + Duration::from_secs(20);
        while self.shut.load(Ordering::SeqCst) && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
        self.inner.embed(kind, texts)
    }
}

/// The real engine, one vector short: it drops the last vector it computed.
struct Short {
    inner: Arc<Inference>,
}

impl Embedder for Short {
    fn info(&self) -> &ModelInfo {
        self.inner.info()
    }

    fn embed(&self, kind: EmbedderKind, texts: &[String]) -> Result<Vec<Embedded>, InferError> {
        let mut vectors = self.inner.embed(kind, texts)?;
        vectors.pop();
        Ok(vectors)
    }
}

/// A MODEL THAT GIVES TOO FEW VECTORS IS REFUSED, NOT FLATTENED. Three texts,
/// the middle one cached, so the two misses go to the model and its answer is
/// merged back by index: the partial-hit path. The model gives one vector for
/// the two misses. The call answers INTERNAL; it never returns two vectors for
/// three texts.
#[tokio::test]
async fn a_model_that_gives_too_few_vectors_is_refused_internal() {
    let inner = engine(BERT, Family::Bert, 8);
    let embed = service(
        Arc::new(Short {
            inner: inner.clone(),
        }),
        live(1_000).await,
    );
    let texts = fresh(3);
    seed(
        &plan_key(&digest(&inner), EmbedKind::Query, &texts[1]),
        payload(&sentinel(7.5, dim(&inner)), false),
    )
    .await;

    let status = embed
        .embed(Request::new(request(EmbedKind::Query, &texts)))
        .await
        .expect_err("two vectors for three texts must not answer OK");
    assert_eq!(status.code(), Code::Internal, "{status:?}");
}

/// A REQUEST WHOSE EVERY TEXT IS CACHED ASKS FOR NO PERMIT. With the one
/// permit held by a gated call, a call with no deadline whose texts are all
/// seeded answers OK with the seeded vectors; the same call with one text
/// missing still answers DEADLINE_EXCEEDED at once, within 500 ms (#1392), and
/// reaches no inference.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_text_cached_needs_no_permit_and_one_miss_is_refused_at_once() {
    let inner = engine(BERT, Family::Bert, 8);
    let gated = Arc::new(Gated {
        inner: inner.clone(),
        shut: AtomicBool::new(true),
        calls: AtomicUsize::new(0),
    });
    let embed = service(gated.clone(), live(1_000).await);
    let texts = fresh(3);
    let mut seeded = Vec::new();
    for (i, text) in texts.iter().enumerate() {
        let values = sentinel(100.0 * (i + 1) as f32, dim(&inner));
        let key = plan_key(&digest(&inner), EmbedKind::Query, text);
        seed(&key, payload(&values, false)).await;
        seeded.push(values);
    }

    let holder = {
        let embed = embed.clone();
        tokio::spawn(async move { call(&embed, request(EmbedKind::Query, &fresh(1))).await })
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    while gated.calls.load(Ordering::SeqCst) == 0 {
        assert!(
            Instant::now() < deadline,
            "the holder never reached inference"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let answer = tokio::time::timeout(
        Duration::from_secs(5),
        call(&embed, request(EmbedKind::Query, &texts)),
    )
    .await
    .expect("an all-cached call does not wait for the held permit");
    let served: Vec<Vec<f32>> = answer.embeddings.into_iter().map(|e| e.values).collect();
    assert_eq!(served, seeded, "every text served from the cache, in order");

    let mut with_miss = texts.clone();
    with_miss.push(format!("{} a text nobody cached", nonce()));
    let started = Instant::now();
    let status = tokio::time::timeout(
        Duration::from_secs(5),
        embed.embed(Request::new(request(EmbedKind::Query, &with_miss))),
    )
    .await
    .expect("a call with a miss answers")
    .expect_err("no permit is free and the call has no deadline");
    assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "{:?}: refused at once (#1392)",
        started.elapsed()
    );
    assert_eq!(
        gated.calls.load(Ordering::SeqCst),
        1,
        "only the holder ran inference"
    );

    gated.shut.store(false, Ordering::SeqCst);
    holder.await.expect("the holder answers");
}

/// THE WRITE STAYS OFF THE ANSWER PATH. The relay answers the read and
/// swallows every reply from the first `SET` on, so a write never completes
/// within the 1,000 ms timeout. The call answers well inside it, and the write
/// WAS sent (the case measured the path it claims to).
#[tokio::test]
async fn the_answer_does_not_wait_for_the_write() {
    let relay = Relay::start().await;
    let engine = engine(BERT, Family::Bert, 8);
    let texts = fresh(4);
    let reference = call(&uncached(&engine), request(EmbedKind::Query, &texts)).await;
    let embed = service(engine.clone(), relay.cache(1_000).await);

    relay.swallow_writes();
    let started = Instant::now();
    let answer = call(&embed, request(EmbedKind::Query, &texts)).await;
    let took = started.elapsed();

    assert_eq!(bits(&answer), bits(&reference), "every text was computed");
    assert!(
        took < Duration::from_millis(500),
        "{took:?}: the answer waited on a write that never completes"
    );
    let deadline = Instant::now() + Duration::from_secs(2);
    while !relay.write_seen() {
        assert!(Instant::now() < deadline, "embed never sent the write");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// THE CALLER'S DEADLINE BOUNDS THE READ. With Valkey stalled, a 1,000 ms
/// cache timeout and a 200 ms `grpc-timeout`, the call answers in under
/// 500 ms: the read stopped at the deadline, not at the timeout.
#[tokio::test]
async fn the_callers_deadline_bounds_the_cache_read() {
    let relay = Relay::start().await;
    let engine = engine(BERT, Family::Bert, 8);
    let embed = service(engine.clone(), relay.cache(1_000).await);

    relay.stall();
    let mut req = Request::new(request(EmbedKind::Query, &fresh(2)));
    req.metadata_mut()
        .insert("grpc-timeout", "200m".parse().expect("metadata"));
    let started = Instant::now();
    let result = tokio::time::timeout(Duration::from_secs(10), embed.embed(req))
        .await
        .expect("the call answers");
    let took = started.elapsed();

    assert!(
        took < Duration::from_millis(500),
        "{took:?}: the read ran past the 200 ms deadline"
    );
    if let Err(status) = result {
        assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
    }
}

/// The criterion: the cache is the D19 library's, and no Valkey client code
/// lives in the crate itself. `yadgar-cache` is a direct normal dependency;
/// `redis` is not, and no source file under `src/` names it.
#[test]
fn the_cache_is_the_libraries_and_the_crate_holds_no_valkey_client() {
    let cargo = std::env::var("CARGO").expect("cargo test sets CARGO");
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let out = std::process::Command::new(cargo)
        .args(["tree", "--locked", "--edges", "normal", "--depth", "1"])
        .args(["--prefix", "depth", "--manifest-path"])
        .arg(&manifest)
        .output()
        .expect("cargo tree");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let tree = String::from_utf8_lossy(&out.stdout);
    let direct: Vec<&str> = tree
        .lines()
        .filter_map(|l| l.strip_prefix('1'))
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    assert!(direct.contains(&"yadgar-cache"), "{direct:?}");
    assert!(direct.contains(&"tonic"), "the listing is real: {direct:?}");
    assert!(!direct.contains(&"redis"), "redis is a direct dependency");

    let mut named = Vec::new();
    let mut dirs = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("src") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                dirs.push(path);
            } else if std::fs::read_to_string(&path)
                .expect("source")
                .contains("redis")
            {
                named.push(path);
            }
        }
    }
    assert!(named.is_empty(), "these name redis: {named:?}");
}
