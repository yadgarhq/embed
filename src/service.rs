//! `yadgar.embed.v1.EmbedService` (E2): the request bounds, the caller's
//! deadline, and the vectors.
//!
//! **EVERY REFUSAL IS DECIDED BEFORE A PERMIT IS ASKED FOR.** An absent
//! `Scope`, an `UNSPECIFIED` or unknown kind, no texts, an empty text or more
//! than 64 texts answers INVALID_ARGUMENT, and no inference runs. A request
//! that finds no permit before its deadline answers DEADLINE_EXCEEDED and runs
//! none either, and a request with no deadline finds no free permit at once
//! and answers the same (`pool.rs`, #1392).

use std::sync::Arc;
use std::time::Duration;

use prost::Message;
use tonic::service::Routes;
use tonic::{Request, Response, Status};
use yadgar_telemetry::grpc::status_name;
use yadgar_telemetry::observe::{Call, Outcome};
use yadgar_telemetry::pb::yadgar::telemetry::v1::Kind as CallKind;

use crate::infer::{Embedder, Kind};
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

/// The `EmbedService` implementation: the embedder boot built, and the pool
/// its inference runs on.
#[derive(Clone)]
pub struct Embed {
    embedder: Arc<dyn Embedder>,
    pool: Arc<Pool>,
}

impl Embed {
    pub fn new(embedder: Arc<dyn Embedder>, pool: Pool) -> Self {
        Self {
            embedder,
            pool: Arc::new(pool),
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
    async fn answer(
        &self,
        deadline: Option<tokio::time::Instant>,
        req: EmbedRequest,
    ) -> Result<Response<EmbedResponse>, Status> {
        let (kind, texts) = validate(req)?;
        let embedder = self.embedder.clone();
        let vectors = self
            .pool
            .run(deadline, move || embedder.embed(kind, &texts))
            .await
            .map_err(|e| match e {
                PoolError::DeadlineExceeded => Status::deadline_exceeded(e.to_string()),
                PoolError::Build(_) | PoolError::Failed(_) => Status::internal(e.to_string()),
            })?
            .map_err(|e| Status::internal(e.to_string()))?;
        let info = self.embedder.info();
        Ok(Response::new(EmbedResponse {
            embeddings: vectors
                .into_iter()
                .map(|e| Embedding {
                    values: e.values,
                    truncated: e.truncated,
                })
                .collect(),
            model: info.id.clone(),
            checkpoint_sha256: info.digest.clone(),
            dimensions: u32::try_from(info.dimension)
                .map_err(|_| Status::internal("the model's dimension does not fit a u32"))?,
        }))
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
