//! HTTP API (OpenAI uslubida) va WebSocket orqali realtime.
//!
//! * `POST /v1/audio/transcriptions` — fayl (multipart `file`), OpenAI mijozlari bilan mos;
//! * `GET  /v1/realtime` — WebSocket: binar PCM (16 kHz mono) yuboriladi, JSON matn qaytadi;
//! * `GET  /health`, `GET /v1/models`.

use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Multipart, Query, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;

use crate::audio::{Encoding, PcmBuffer};
use crate::engine::Transcript;
use crate::service::{Service, ServiceError};

pub struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.0.is_server_error() { "server_error" } else { "invalid_request_error" };
        (self.0, Json(json!({"error": {"message": self.1, "type": kind}}))).into_response()
    }
}

impl From<ServiceError> for ApiError {
    fn from(e: ServiceError) -> Self {
        let status = match &e {
            ServiceError::BadRequest(_) => StatusCode::BAD_REQUEST,
            ServiceError::TooLong { .. } => StatusCode::PAYLOAD_TOO_LARGE,
            ServiceError::Busy => StatusCode::SERVICE_UNAVAILABLE,
            ServiceError::Internal(err) => {
                tracing::error!("ichki xato: {err:#}");
                StatusCode::INTERNAL_SERVER_ERROR
            }
        };
        Self(status, e.to_string())
    }
}

fn bad(msg: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, msg.into())
}

pub fn router(svc: Arc<Service>, max_upload_bytes: usize) -> Router {
    let api = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/realtime", get(realtime))
        .layer(middleware::from_fn_with_state(Arc::clone(&svc), auth));
    Router::new()
        .route("/health", get(health))
        .merge(api)
        .layer(DefaultBodyLimit::max(max_upload_bytes))
        .with_state(svc)
}

/// `API_KEY` o'rnatilgan bo'lsa: `Authorization: Bearer <kalit>` (brauzer WebSocket uchun `?api_key=`).
async fn auth(State(svc): State<Arc<Service>>, req: Request, next: Next) -> Response {
    let bearer = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::to_owned);
    let query = req.uri().query().and_then(|q| {
        q.split('&').find_map(|kv| kv.strip_prefix("api_key=").map(str::to_owned))
    });
    if svc.authorized(bearer.as_deref().or(query.as_deref())) {
        next.run(req).await
    } else {
        ApiError(StatusCode::UNAUTHORIZED, "API kaliti noto'g'ri yoki yo'q".into()).into_response()
    }
}

async fn health(State(svc): State<Arc<Service>>) -> impl IntoResponse {
    let m = &svc.engine.meta;
    Json(json!({
        "status": "ok",
        "device": svc.engine.device.to_string(),
        "model": m.model,
        "revision": m.revision,
        "heads": svc.engine.head_names().collect::<Vec<_>>(),
        "languages": m.languages,
        "realtime_context_ms": m.context_ms(),
    }))
}

async fn models(State(svc): State<Arc<Service>>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{"id": "gigaam-v2", "object": "model", "owned_by": "uzbek-voice", "root": svc.engine.meta.model}],
    }))
}

async fn transcriptions(State(svc): State<Arc<Service>>, mut form: Multipart) -> Result<Response, ApiError> {
    let (mut file, mut language, mut head, mut format) = (None, None, None, String::from("json"));
    while let Some(field) = form.next_field().await.map_err(|e| bad(format!("multipart: {e}")))? {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => file = Some(field.bytes().await.map_err(|e| bad(format!("file: {e}")))?),
            "language" | "head" | "response_format" => {
                let value = field.text().await.map_err(|e| bad(format!("{name}: {e}")))?;
                match name.as_str() {
                    "language" => language = Some(value),
                    "head" => head = Some(value),
                    _ => format = value,
                }
            }
            _ => {} // model, prompt, temperature: e'tiborga olinmaydi
        }
    }
    let file = file.ok_or_else(|| bad("`file` maydoni kerak"))?;
    let opts = svc.options(head.as_deref(), language.as_deref())?;
    let lang = language.unwrap_or_else(|| svc.default_language.clone());
    let t = svc.transcribe_bytes(&file, opts, None).await?;
    Ok(match format.as_str() {
        "json" => Json(json!({"text": t.text})).into_response(),
        "text" => t.text.into_response(),
        "verbose_json" => Json(verbose(&t, &lang)).into_response(),
        "srt" => subtitles(&t, false).into_response(),
        "vtt" => ([(header::CONTENT_TYPE, "text/vtt; charset=utf-8")], subtitles(&t, true)).into_response(),
        other => return Err(bad(format!("response_format: {other} (json, text, verbose_json, srt, vtt)"))),
    })
}

fn verbose(t: &Transcript, language: &str) -> serde_json::Value {
    let segments: Vec<_> = t
        .segments
        .iter()
        .enumerate()
        .map(|(i, s)| json!({"id": i, "start": s.start, "end": s.end, "text": s.text}))
        .collect();
    json!({"task": "transcribe", "language": language, "duration": t.duration, "text": t.text, "segments": segments})
}

fn timestamp(seconds: f64, vtt: bool) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    let (h, m, s, ms) = (ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000);
    format!("{h:02}:{m:02}:{s:02}{}{ms:03}", if vtt { '.' } else { ',' })
}

fn subtitles(t: &Transcript, vtt: bool) -> String {
    let mut out = String::from(if vtt { "WEBVTT\n\n" } else { "" });
    for (i, s) in t.segments.iter().filter(|s| !s.text.is_empty()).enumerate() {
        if !vtt {
            out.push_str(&format!("{}\n", i + 1));
        }
        out.push_str(&format!("{} --> {}\n{}\n\n", timestamp(s.start, vtt), timestamp(s.end, vtt), s.text));
    }
    out
}

#[derive(Deserialize)]
struct RealtimeQuery {
    language: Option<String>,
    head: Option<String>,
    context_ms: Option<u32>,
    encoding: Option<String>,
    final_pass: Option<bool>,
}

async fn realtime(
    State(svc): State<Arc<Service>>,
    Query(q): Query<RealtimeQuery>,
    ws: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    let encoding: Encoding = q.encoding.as_deref().unwrap_or("").parse().map_err(bad)?;
    let opts = svc.options(q.head.as_deref(), q.language.as_deref())?;
    let session = svc.open_stream(&opts, q.context_ms, q.final_pass)?;
    let head = opts.head.clone();
    Ok(ws.on_upgrade(move |socket| async move {
        if let Err(e) = run_realtime(socket, session, encoding, head).await {
            tracing::debug!("realtime yopildi: {e:#}");
        }
    }))
}

async fn send(socket: &mut WebSocket, value: serde_json::Value) -> anyhow::Result<()> {
    socket.send(Message::Text(value.to_string().into())).await?;
    Ok(())
}

async fn run_realtime(
    mut socket: WebSocket,
    mut session: crate::service::StreamSession,
    encoding: Encoding,
    head: String,
) -> anyhow::Result<()> {
    let started = std::time::Instant::now();
    send(
        &mut socket,
        json!({
            "type": "ready",
            "sample_rate": session.stream.sample_rate(),
            "encoding": if encoding == Encoding::PcmS16 { "pcm_s16le" } else { "pcm_f32le" },
            "context_ms": session.stream.context_ms(),
            "head": head,
        }),
    )
    .await?;
    let mut pcm = PcmBuffer::new(encoding);
    while let Some(msg) = socket.recv().await {
        let finish = match msg? {
            Message::Binary(bytes) => {
                let (s, delta) = session.push(pcm.push(&bytes)).await;
                session = s;
                match delta {
                    Ok(d) if !d.is_empty() => send(&mut socket, json!({"type": "delta", "text": d})).await?,
                    Ok(_) => {}
                    Err(e) => {
                        send(&mut socket, json!({"type": "error", "message": e.to_string()})).await?;
                        break;
                    }
                }
                false
            }
            Message::Text(text) => {
                let kind = serde_json::from_str::<serde_json::Value>(&text)
                    .ok()
                    .and_then(|v| v.get("type").and_then(|t| t.as_str()).map(str::to_owned));
                match kind.as_deref() {
                    Some("end" | "finish" | "stop") => true,
                    _ => {
                        send(&mut socket, json!({"type": "error", "message": "kutilgan: binar PCM yoki {\"type\":\"end\"}"})).await?;
                        false
                    }
                }
            }
            Message::Close(_) => break,
            _ => false,
        };
        if finish {
            let (s, delta) = session.finish().await;
            session = s;
            if let Ok(d) = delta.as_ref()
                && !d.is_empty()
            {
                send(&mut socket, json!({"type": "delta", "text": d})).await?;
            }
            send(
                &mut socket,
                json!({
                    "type": "final",
                    "text": session.stream.text().trim(),
                    "duration": session.stream.duration(),
                    "final_pass": session.stream.final_pass(),
                }),
            )
            .await?;
            let _ = socket.send(Message::Close(None)).await;
            break;
        }
    }
    tracing::info!("realtime: audio {:.1} s, ulanish {:.1} s", session.stream.duration(), started.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Segment;

    #[test]
    fn srt_and_vtt() {
        let t = Transcript {
            text: "salom dunyo".into(),
            duration: 3.5,
            segments: vec![
                Segment { start: 0.0, end: 1.25, text: "salom".into() },
                Segment { start: 1.5, end: 3661.5, text: "dunyo".into() },
            ],
        };
        assert_eq!(subtitles(&t, false), "1\n00:00:00,000 --> 00:00:01,250\nsalom\n\n2\n00:00:01,500 --> 01:01:01,500\ndunyo\n\n");
        assert!(subtitles(&t, true).starts_with("WEBVTT\n\n00:00:00.000 --> 00:00:01.250\nsalom"));
    }
}
