//! The bounded blocking pool (E2): permits, the caller's deadline, and the
//! tokio workers it keeps free.
//!
//! **A 3 s EMBEDDING IS A TEST EMBEDDER, NOT A BIG MODEL.** The tiny encoders
//! answer in milliseconds, so `Slow` wraps the real engine behind the
//! `Embedder` seam the service holds, BLOCKS its thread for 3 s with
//! `std::thread::sleep`, and counts the calls that reached it. A pool that ran
//! inference on a tokio worker would stall the `current_thread` runtime below
//! for those 3 s, and the health case would fail.

mod support;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::Code;
use yadgar_embed::cache::VectorCache;
use yadgar_embed::infer::{Embedded, Embedder, InferError, Inference, Kind};
use yadgar_embed::model::{Family, ModelInfo};
use yadgar_embed::pb::yadgar::common::v1::Scope;
use yadgar_embed::pb::yadgar::embed::v1::embed_service_client::EmbedServiceClient;
use yadgar_embed::pb::yadgar::embed::v1::{EmbedKind, EmbedRequest};
use yadgar_embed::pool::{Pool, PoolError};
use yadgar_embed::service::{routes, Embed};

/// How long `Slow` holds its thread, and so its permit.
const HOLD: Duration = Duration::from_secs(3);

/// The real engine, slowed down, counting the calls that reached it.
struct Slow {
    inner: Inference,
    calls: AtomicUsize,
    /// Set once the 3 s hold is over: a probe that answers while it is still
    /// false answered DURING the embedding.
    done: AtomicBool,
}

impl Embedder for Slow {
    fn info(&self) -> &ModelInfo {
        self.inner.info()
    }

    fn embed(&self, kind: Kind, texts: &[String]) -> Result<Vec<Embedded>, InferError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(HOLD);
        self.done.store(true, Ordering::SeqCst);
        self.inner.embed(kind, texts)
    }
}

fn slow() -> Arc<Slow> {
    let dir = support::test_model_dir(support::BERT);
    Arc::new(Slow {
        inner: Inference::new(support::load_dir(&dir, Family::Bert), 8),
        calls: AtomicUsize::new(0),
        done: AtomicBool::new(false),
    })
}

/// `routes` over `embedder` with one permit, served on loopback.
async fn serve(embedder: Arc<Slow>) -> (EmbedServiceClient<tonic::transport::Channel>, u16) {
    let embed = Embed::new(
        embedder,
        Pool::new(2, 1).expect("a pool"),
        Arc::new(VectorCache::disabled()),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_routes(routes(embed))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let client = EmbedServiceClient::connect(format!("http://127.0.0.1:{port}"))
        .await
        .expect("the loopback server accepts");
    (client, port)
}

fn request(scope: bool) -> EmbedRequest {
    EmbedRequest {
        scope: scope.then(|| Scope {
            request_id: "req-pool".to_string(),
            ..Default::default()
        }),
        kind: EmbedKind::Query as i32,
        texts: vec!["borrow checker".to_string()],
    }
}

/// Wait until `ready` holds, polling, or fail after 10 s. A fixed sleep would
/// assume the holder has its permit by then; on a slow runner the second
/// request could take the permit first.
async fn until(what: &str, ready: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ready() {
        assert!(Instant::now() < deadline, "waited 10 s for {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// The pool alone: a job holding the one permit, and a second whose deadline
/// passes first. The second never runs.
#[tokio::test]
async fn a_job_with_no_permit_before_its_deadline_is_refused_and_never_runs() {
    let pool = Arc::new(Pool::new(2, 1).expect("a pool"));
    let holding = Arc::new(AtomicUsize::new(0));
    let holder = {
        let pool = pool.clone();
        let holding = holding.clone();
        tokio::spawn(async move {
            pool.run(None, move || {
                holding.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(HOLD)
            })
            .await
        })
    };
    until("the holder to run", || holding.load(Ordering::SeqCst) == 1).await;
    let ran = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    let counted = ran.clone();
    let second = pool
        .run(Some(deadline), move || {
            counted.fetch_add(1, Ordering::SeqCst)
        })
        .await;
    assert!(
        matches!(second, Err(PoolError::DeadlineExceeded)),
        "{second:?}"
    );
    assert!(started.elapsed() < Duration::from_millis(1500));
    holder.await.unwrap().expect("the holder runs");
    assert_eq!(ran.load(Ordering::SeqCst), 0, "the refused job never ran");
}

/// #1392: a job that states NO deadline never waits. With the permit held it
/// is refused at once and never runs, so the waiters are capped at zero for
/// such callers. With a permit free it runs.
///
/// MUTATION: let `None` wait on the semaphore again and the refusal arrives
/// only after the 3 s hold, and the `took` assertion fails.
#[tokio::test]
async fn a_job_with_no_deadline_and_no_free_permit_is_refused_at_once_and_never_runs() {
    let pool = Arc::new(Pool::new(2, 1).expect("a pool"));
    assert_eq!(
        pool.run(None, || 7).await.expect("a free permit runs it"),
        7
    );
    let holding = Arc::new(AtomicUsize::new(0));
    let holder = {
        let pool = pool.clone();
        let holding = holding.clone();
        tokio::spawn(async move {
            pool.run(None, move || {
                holding.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(HOLD)
            })
            .await
        })
    };
    until("the holder to run", || holding.load(Ordering::SeqCst) == 1).await;
    let ran = Arc::new(AtomicUsize::new(0));
    let counted = ran.clone();
    let started = Instant::now();
    let second = pool
        .run(None, move || counted.fetch_add(1, Ordering::SeqCst))
        .await;
    let took = started.elapsed();
    assert!(
        matches!(second, Err(PoolError::DeadlineExceeded)),
        "{second:?}"
    );
    assert!(took < Duration::from_millis(500), "waited {took:?}");
    holder.await.unwrap().expect("the holder runs");
    assert_eq!(ran.load(Ordering::SeqCst), 0, "the refused job never ran");
}

/// #1392 OVER A REAL SERVER: a request with no `grpc-timeout`, while the one
/// permit is held, answers DEADLINE_EXCEEDED at once and runs no inference.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_with_no_grpc_timeout_and_no_free_permit_answers_at_once() {
    let embedder = slow();
    let (client, _) = serve(embedder.clone()).await;
    let mut holder = client.clone();
    let holding = tokio::spawn(async move { holder.embed(request(true)).await });
    until("the holder's embedding to start", || {
        embedder.calls.load(Ordering::SeqCst) == 1
    })
    .await;

    let mut second = client.clone();
    let started = Instant::now();
    let status = second
        .embed(request(true))
        .await
        .expect_err("no permit and no deadline");
    let took = started.elapsed();
    assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
    assert!(took < Duration::from_millis(500), "waited {took:?}");
    assert_eq!(
        embedder.calls.load(Ordering::SeqCst),
        1,
        "the second request ran no inference"
    );
    holding.await.unwrap().expect("the holder answers");
}

/// The pool's threads are `EMBED_INFERENCE_THREADS`: the job runs inside a
/// rayon pool of that size, which candle's matrix products then use.
#[tokio::test]
async fn a_job_runs_on_a_pool_of_the_configured_threads() {
    for threads in [1, 3] {
        let pool = Pool::new(threads, 1).expect("a pool");
        let seen = pool
            .run(None, rayon::current_num_threads)
            .await
            .expect("runs");
        assert_eq!(seen, threads);
    }
}

/// THE CRITERION, OVER A REAL SERVER: `EMBED_INFERENCE_CONCURRENCY=1`, one
/// request holding the permit for 3 s, and a second with `grpc-timeout` 1 s.
/// The second answers DEADLINE_EXCEEDED within 1.5 s and runs no inference.
///
/// tonic's own server timer cancels a call at its `grpc-timeout` with
/// CANCELLED, so this case fails if the permit wait ends AT the deadline
/// rather than before it. Five rounds, because that race is a timing one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_with_no_permit_before_its_grpc_timeout_answers_deadline_exceeded() {
    for round in 0..5 {
        let embedder = slow();
        let (client, _) = serve(embedder.clone()).await;
        let mut holder = client.clone();
        let holding = tokio::spawn(async move { holder.embed(request(true)).await });
        until("the holder's embedding to start", || {
            embedder.calls.load(Ordering::SeqCst) == 1
        })
        .await;

        let mut second = client.clone();
        let mut req = tonic::Request::new(request(true));
        req.set_timeout(Duration::from_secs(1));
        let started = Instant::now();
        let status = second.embed(req).await.expect_err("no permit in time");
        let took = started.elapsed();
        assert_eq!(
            status.code(),
            Code::DeadlineExceeded,
            "round {round}: {status:?}"
        );
        assert!(
            took < Duration::from_millis(1500),
            "round {round}: {took:?}"
        );
        assert_eq!(
            embedder.calls.load(Ordering::SeqCst),
            1,
            "round {round}: the second request ran no inference"
        );
        holding.await.unwrap().expect("the holder answers");
    }
}

/// THE TOKIO WORKERS STAY FREE: during a 3 s embedding, on a runtime with ONE
/// thread, a TCP connect (the chart's readiness probe) and a call that needs no
/// inference each answer within 100 ms, and BOTH answer before the embedding
/// is done. Without that last check the case passes with inference inline on
/// the worker: the wait for the embedding to start returns only after the
/// blocked worker is free again, and the probes then answer at once.
///
/// MUTATION: run the job inline (`threads.install(job)` without
/// `spawn_blocking`) and the `done` assertion fails.
#[tokio::test(flavor = "current_thread")]
async fn a_health_call_answers_within_100_ms_during_a_3_s_embedding() {
    let embedder = slow();
    let (client, port) = serve(embedder.clone()).await;
    let mut holder = client.clone();
    let holding = tokio::spawn(async move { holder.embed(request(true)).await });
    until("the embedding to start", || {
        embedder.calls.load(Ordering::SeqCst) == 1
    })
    .await;

    let started = Instant::now();
    tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .expect("the readiness probe connects");
    let took = started.elapsed();
    assert!(
        took < Duration::from_millis(100),
        "the connect took {took:?}"
    );

    let mut probe = client.clone();
    let started = Instant::now();
    let status = probe.embed(request(false)).await.expect_err("no Scope");
    let took = started.elapsed();
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(took < Duration::from_millis(100), "the call took {took:?}");
    assert!(
        !embedder.done.load(Ordering::SeqCst),
        "the probes answered DURING the embedding"
    );
    holding.await.unwrap().expect("the embedding finishes");
}
