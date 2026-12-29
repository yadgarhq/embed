//! `yadgar.embed.v1.EmbedService`, as stage E1 serves it: routed, recorded,
//! and answering `UNIMPLEMENTED` (E2 serves the embedding).
//!
//! **THE STUB IS REGISTERED, NOT ABSENT.** tonic answers `UNIMPLEMENTED` with
//! an empty message for a method nobody registered, so an absent service and
//! this stub would share a status code. The message below is the difference,
//! and `tests/boot.rs` asserts it: a deleted `add_service` turns that case red.

use tonic::service::Routes;
use tonic::{Request, Response, Status};
use yadgar_telemetry::grpc::status_name;
use yadgar_telemetry::observe::{Call, Outcome};
use yadgar_telemetry::pb::yadgar::telemetry::v1::Kind;

use crate::model::ModelInfo;
use crate::pb::yadgar::common::v1::Scope;
use crate::pb::yadgar::embed::v1::embed_service_server::{EmbedService, EmbedServiceServer};
use crate::pb::yadgar::embed::v1::{EmbedRequest, EmbedResponse};

/// The service label on every call record (D67).
pub const SERVICE: &str = "embed";

/// What `Embed` answers until E2.
pub const NOT_YET: &str = "Embed is not served yet: stage E2 adds inference. This \
     process has loaded its model and checked its digest (E1)";

/// The `EmbedService` implementation. It holds what boot loaded, so E2 adds
/// inference without changing how `main` builds it.
#[derive(Debug, Clone)]
pub struct Embed {
    info: ModelInfo,
}

impl Embed {
    pub fn new(info: ModelInfo) -> Self {
        Self { info }
    }

    /// The model this service was booted with.
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }
}

/// The telemetry scope of a request. `embed` reads no record, so the scope is
/// for the call record only (`request_id`, D67).
fn tel_scope(scope: Option<&Scope>) -> yadgar_telemetry::observe::Scope {
    yadgar_telemetry::observe::Scope {
        request_id: scope.map(|s| s.request_id.clone()).unwrap_or_default(),
        instance_id: scope.map(|s| s.instance_id.clone()).unwrap_or_default(),
        user_id: scope.map(|s| s.user_id.clone()).unwrap_or_default(),
        project_id: scope.map(|s| s.project_id.clone()).unwrap_or_default(),
    }
}

#[tonic::async_trait]
impl EmbedService for Embed {
    async fn embed(
        &self,
        request: Request<EmbedRequest>,
    ) -> Result<Response<EmbedResponse>, Status> {
        let req = request.into_inner();
        let call = Call::start(SERVICE, "Embed", Kind::Read, tel_scope(req.scope.as_ref()));
        call.run(
            async { Err(Status::unimplemented(NOT_YET)) },
            |_: &Response<EmbedResponse>| Outcome::default(),
            status_name,
        )
        .await
    }
}

/// The routes `main` serves: `EmbedService`, backed by the loaded model.
pub fn routes(info: ModelInfo) -> Routes {
    Routes::new(EmbedServiceServer::new(Embed::new(info)))
}
