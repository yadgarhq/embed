//! `yadgar.embed.v1.EmbedService` (E2): the request bounds, the caller's
//! deadline, and the vectors.
//!
//! **EVERY REFUSAL IS DECIDED BEFORE A PERMIT IS ASKED FOR.** An absent
//! `Scope`, an `UNSPECIFIED` or unknown kind, no texts, an empty text or more
//! than 64 texts answers INVALID_ARGUMENT, and no inference runs. A request
//! that finds no permit before its deadline answers DEADLINE_EXCEEDED and runs
//! none either, and a request with no deadline finds no free permit at once
//! and answers the same (`pool.rs`, #1392).
//!
//! **A CACHED TEXT RUNS NO INFERENCE (E3, ADR-1661).** Each text is looked up
//! in the D17 vector cache first, in one read bounded by the cache timeout and
//! the caller's deadline. Only the misses are embedded, and their vectors are
//! stored without the answer waiting. A request whose every text is cached
//! asks for no permit. A cache fault is a miss: it never fails the request.

use std::sync::Arc;
use std::time::Duration;

use prost::Message;
use tonic::service::Routes;
use tonic::{Request, Response, Status};
use yadgar_cache::Key;
use yadgar_telemetry::grpc::status_name;
use yadgar_telemetry::observe::{Call, Outcome};
use yadgar_telemetry::pb::yadgar::telemetry::v1::Kind as CallKind;

use crate::cache::VectorCache;
use crate::infer::{Embedded, Embedder, Kind};
use crate::pb::yadgar::common::v1::Scope;
use crate::pb::yadgar::embed::v1::embed_service_server::{EmbedService, EmbedServiceServer};
use crate::pb::yadgar::embed::v1::{EmbedKind, EmbedRequest, EmbedResponse, Embedding};
use crate::pool::{grpc_timeout, Pool, PoolError};

/// The service label on every call record (D67).
pub const SERVICE: &str = "embed";

/// The most texts one request may carry (the proto's 1..64).
pub const MAX_TEXTS: usize = 64;

/// How long before the caller's deadline the permit wait gives up.
///
/// tonic's server cancels a call at its `grpc-timeout` with CANCELLED, on a
/// timer armed BEFORE this handler runs. A wait that ended at the deadline
/// itself would race that timer and lose, and the caller would read CANCELLED
/// where the contract says DEADLINE_EXCEEDED. Giving up this much earlier lets
/// the refusal leave first. Decided under ADR-1804.
pub const ANSWER_RESERVE: Duration = Duration::from_millis(50);

/// The `EmbedService` implementation: the embedder boot built, the pool its
/// inference runs on, and the vector cache in front of both (E3).
#[derive(Clone)]
pub struct Embed {
    embedder: Arc<dyn Embedder>,
    pool: Arc<Pool>,
    cache: Arc<VectorCache>,
}

impl Embed {
    pub fn new(embedder: Arc<dyn Embedder>, pool: Pool, cache: Arc<VectorCache>) -> Self {
        Self {
            embedder,
            pool: Arc::new(pool),
            cache,
        }
    }
}

/// The telemetry scope of a request. `embed` reads no record, so the scope is
/// for the call record only (`request_id`, D67); the telemetry crate caps it.
fn tel_scope(scope: Option<&Scope>) -> yadgar_telemetry::observe::Scope {
    yadgar_telemetry::observe::Scope {
        request_id: scope.map(|s| s.request_id.clone()).unwrap_or_default(),
        instance_id: scope.map(|s| s.instance_id.clone()).unwrap_or_default(),
        user_id: scope.map(|s| s.user_id.clone()).unwrap_or_default(),
        project_id: scope.map(|s| s.project_id.clone()).unwrap_or_default(),
    }
}

/// The request's kind and texts, or the INVALID_ARGUMENT that refuses it.
fn validate(req: EmbedRequest) -> Result<(Kind, Vec<String>), Status> {
    if req.scope.is_none() {
        return Err(Status::invalid_argument(
            "scope is required: an EmbedRequest with no Scope is refused",
        ));
    }
    let kind = match EmbedKind::try_from(req.kind) {
        Ok(EmbedKind::Query) => Kind::Query,
        Ok(EmbedKind::Document) => Kind::Document,
        Ok(EmbedKind::Unspecified) | Err(_) => {
            return Err(Status::invalid_argument(format!(
                "kind {} is refused: send EMBED_KIND_QUERY or EMBED_KIND_DOCUMENT",
                req.kind
            )))
        }
    };
    let count = req.texts.len();
    if count == 0 || count > MAX_TEXTS {
        return Err(Status::invalid_argument(format!(
            "{count} texts: a request carries 1 to {MAX_TEXTS}"
        )));
    }
    if let Some(i) = req.texts.iter().position(String::is_empty) {
        return Err(Status::invalid_argument(format!(
            "text {i} is empty: no text may be"
        )));
    }
    Ok((kind, req.texts))
}

impl Embed {
    /// The answer to a valid request: each text's vector from the cache when
    /// it holds one, from the model when it does not (E3), in request order.
    async fn answer(
        &self,
        deadline: Option<tokio::time::Instant>,
        req: EmbedRequest,
    ) -> Result<Response<EmbedResponse>, Status> {
        let (kind, texts) = validate(req)?;
        let info = self.embedder.info();
        let keys: Vec<Key> = texts
            .iter()
            .map(|t| {
                self.cache
                    .key(&info.digest, info.overrides.as_deref(), kind, t)
            })
            .collect();
        // ONE READ FOR EVERY TEXT, BEFORE A PERMIT IS ASKED FOR. It is bounded
        // by the cache timeout and by the caller's deadline, whichever comes
        // first; with no deadline, by the timeout alone (#1392). A fault is a
        // miss: the text is computed (ADR-1661).
        let mut vectors = self
            .cache
            .lookup(
                &keys,
                info.dimension,
                deadline.map(tokio::time::Instant::into_std),
            )
            .await;
        let missing: Vec<usize> = (0..vectors.len())
            .filter(|&i| vectors[i].is_none())
            .collect();
        // EVERY TEXT CACHED, NO PERMIT: a request that needs no inference does
        // not wait for, or get refused by, a saturated pool.
        if !missing.is_empty() {
            let wanted = missing.iter().map(|&i| texts[i].clone()).collect();
            let computed = self.infer(deadline, kind, wanted).await?;
            // Stored on a spawned task: the answer does not wait for the write.
            let _write = self.cache.store(
                missing
                    .iter()
                    .zip(&computed)
                    .map(|(&i, embedded)| (keys[i].clone(), embedded))
                    .collect(),
            );
            for (i, embedded) in missing.into_iter().zip(computed) {
                vectors[i] = Some(embedded);
            }
        }
        Ok(Response::new(EmbedResponse {
            embeddings: vectors
                .into_iter()
                .flatten()
                .map(|e| Embedding {
                    values: e.values,
                    truncated: e.truncated,
                })
                .collect(),
            model: info.id.clone(),
            checkpoint_sha256: info.checkpoint.clone(),
            dimensions: u32::try_from(info.dimension)
                .map_err(|_| Status::internal("the model's dimension does not fit a u32"))?,
        }))
    }

    /// Embeds `texts` as `kind` on the pool, within the deadline.
    async fn infer(
        &self,
        deadline: Option<tokio::time::Instant>,
        kind: Kind,
        texts: Vec<String>,
    ) -> Result<Vec<Embedded>, Status> {
        let embedder = self.embedder.clone();
        let count = texts.len();
        let vectors = self
            .pool
            .run(deadline, move || embedder.embed(kind, &texts))
            .await
            .map_err(|e| match e {
                PoolError::DeadlineExceeded => Status::deadline_exceeded(e.to_string()),
                PoolError::Build(_) | PoolError::Failed(_) => Status::internal(e.to_string()),
            })?
            .map_err(|e| Status::internal(e.to_string()))?;
        if vectors.len() != count {
            return Err(Status::internal(format!(
                "the model gave {} vectors for {count} texts",
                vectors.len()
            )));
        }
        Ok(vectors)
    }
}

#[tonic::async_trait]
impl EmbedService for Embed {
    async fn embed(
        &self,
        request: Request<EmbedRequest>,
    ) -> Result<Response<EmbedResponse>, Status> {
        // The deadline is read FIRST, so the reserve is measured from as near
        // tonic's own timer as this handler can get.
        let deadline = grpc_timeout(request.metadata())
            .map(|timeout| tokio::time::Instant::now() + timeout.saturating_sub(ANSWER_RESERVE));
        let req = request.into_inner();
        let call = Call::start(
            SERVICE,
            "Embed",
            CallKind::Read,
            tel_scope(req.scope.as_ref()),
        );
        call.run(
            self.answer(deadline, req),
            |response: &Response<EmbedResponse>| Outcome {
                status: "OK",
                encoded_bytes: Some(response.get_ref().encoded_len() as u64),
                rows: u32::try_from(response.get_ref().embeddings.len()).unwrap_or(u32::MAX),
                ..Default::default()
            },
            status_name,
        )
        .await
    }
}

/// The routes `main` serves: `EmbedService`, backed by the loaded model.
pub fn routes(embed: Embed) -> Routes {
    Routes::new(EmbedServiceServer::new(embed))
}
