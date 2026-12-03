//! gRPC: `ovoz.v1.Speech` (proto/ovoz/v1/speech.proto) — fayl (`Recognize`) va realtime
//! (`StreamingRecognize`, ikki tomonlama oqim).

use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;

use futures::Stream;
use tonic::{Request, Response, Status, Streaming};

use crate::audio::{Encoding, PcmBuffer};
use crate::service::{Service, ServiceError};

pub mod pb {
    tonic::include_proto!("ovoz.v1");
}

use pb::speech_server::{Speech, SpeechServer};
use pb::streaming_recognize_request::Request as StreamRequest;

impl From<ServiceError> for Status {
    fn from(e: ServiceError) -> Self {
        match &e {
            ServiceError::BadRequest(_) => Status::invalid_argument(e.to_string()),
            ServiceError::TooLong { .. } => Status::out_of_range(e.to_string()),
            ServiceError::Busy => Status::resource_exhausted(e.to_string()),
            ServiceError::Internal(err) => {
                tracing::error!("ichki xato: {err:#}");
                Status::internal(e.to_string())
            }
        }
    }
}

fn non_empty(s: &str) -> Option<&str> {
    (!s.is_empty()).then_some(s)
}

pub struct SpeechService {
    svc: Arc<Service>,
}

impl SpeechService {
    fn check<T>(&self, req: &Request<T>) -> Result<(), Status> {
        let key = req
            .metadata()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "));
        if self.svc.authorized(key) {
            Ok(())
        } else {
            Err(Status::unauthenticated("API kaliti noto'g'ri yoki yo'q"))
        }
    }
}

type ResponseStream = Pin<Box<dyn Stream<Item = Result<pb::StreamingRecognizeResponse, Status>> + Send>>;

#[tonic::async_trait]
impl Speech for SpeechService {
    async fn recognize(&self, req: Request<pb::RecognizeRequest>) -> Result<Response<pb::RecognizeResponse>, Status> {
        self.check(&req)?;
        let req = req.into_inner();
        let cfg = req.config.unwrap_or_default();
        let opts = self.svc.options(non_empty(&cfg.head), non_empty(&cfg.language))?;
        let t = self.svc.transcribe_bytes(&req.audio, opts, None).await?;
        Ok(Response::new(pb::RecognizeResponse {
            text: t.text,
            duration: t.duration,
            segments: t
                .segments
                .into_iter()
                .map(|s| pb::Segment { start: s.start, end: s.end, text: s.text })
                .collect(),
        }))
    }

    type StreamingRecognizeStream = ResponseStream;

    async fn streaming_recognize(
        &self,
        req: Request<Streaming<pb::StreamingRecognizeRequest>>,
    ) -> Result<Response<Self::StreamingRecognizeStream>, Status> {
        self.check(&req)?;
        let mut inbound = req.into_inner();
        let first = inbound.message().await?.ok_or_else(|| Status::invalid_argument("oqim bo'sh"))?;
        let Some(StreamRequest::StreamingConfig(cfg)) = first.request else {
            return Err(Status::invalid_argument("birinchi xabar streaming_config bo'lishi kerak"));
        };
        let rc = cfg.config.clone().unwrap_or_default();
        let opts = self.svc.options(non_empty(&rc.head), non_empty(&rc.language))?;
        let encoding = match cfg.encoding() {
            pb::AudioEncoding::PcmF32le => Encoding::PcmF32,
            _ => Encoding::PcmS16,
        };
        let mut session = self.svc.open_stream(&opts, (cfg.context_ms > 0).then_some(cfg.context_ms), Some(!cfg.disable_final_pass))?;
        let output = async_stream::try_stream! {
            let started = std::time::Instant::now();
            let mut pcm = PcmBuffer::new(encoding);
            while let Some(msg) = inbound.message().await? {
                match msg.request {
                    Some(StreamRequest::Audio(bytes)) => {
                        let (s, delta) = session.push(pcm.push(&bytes)).await;
                        session = s;
                        let delta = delta?;
                        if !delta.is_empty() {
                            yield pb::StreamingRecognizeResponse {
                                delta,
                                text: session.stream.text().to_string(),
                                is_final: false,
                                duration: session.stream.duration(),
                                final_pass: false,
                            };
                        }
                    }
                    Some(StreamRequest::StreamingConfig(_)) => {
                        Err(Status::invalid_argument("streaming_config faqat birinchi xabarda bo'ladi"))?;
                    }
                    None => {}
                }
            }
            let (s, delta) = session.finish().await;
            session = s;
            let delta = delta?;
            tracing::info!("grpc realtime: audio {:.1} s, ulanish {:.1} s", session.stream.duration(), started.elapsed().as_secs_f64());
            yield pb::StreamingRecognizeResponse {
                delta,
                text: session.stream.text().trim().to_string(),
                is_final: true,
                duration: session.stream.duration(),
                final_pass: session.stream.final_pass(),
            };
        };
        Ok(Response::new(Box::pin(output)))
    }
}

pub async fn serve(
    addr: SocketAddr,
    svc: Arc<Service>,
    max_message_bytes: usize,
    shutdown: impl Future<Output = ()> + Send,
) -> anyhow::Result<()> {
    let service = SpeechServer::new(SpeechService { svc })
        .max_decoding_message_size(max_message_bytes)
        .max_encoding_message_size(max_message_bytes);
    tracing::info!("gRPC: {addr}");
    tonic::transport::Server::builder().add_service(service).serve_with_shutdown(addr, shutdown).await?;
    Ok(())
}
