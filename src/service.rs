//! HTTP, gRPC va Telegram bot ishlatadigan umumiy qatlam: navbat, cheklovlar, xatolar.
//!
//! Maxfiylik: audio va matn hech qayerga yozilmaydi; loglarga faqat audio uzunligi va ishlov
//! vaqti tushadi (matn, foydalanuvchi yoki fayl nomi — yo'q).

use std::sync::Arc;
use std::time::Instant;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::audio::Decoder;
use crate::engine::{Engine, Options, Stream, Transcript};

#[derive(Debug, Clone)]
pub struct Limits {
    /// Bir vaqtda ishlanadigan fayllar (qolganlari navbatda kutadi)
    pub max_concurrency: usize,
    /// Bir vaqtdagi realtime oqimlar (oshsa — rad etiladi)
    pub max_streams: usize,
    /// Fayl uchun eng uzun audio (soniya)
    pub max_seconds: f64,
    /// Realtime oqimning eng uzun davomiyligi (soniya)
    pub max_stream_seconds: f64,
    /// Realtime oxirida butun-fayl rejimida qayta o'qiladigan eng uzun oqim (soniya, 0 — o'chiq)
    pub final_pass_seconds: f64,
}

#[derive(Debug)]
pub enum ServiceError {
    BadRequest(String),
    TooLong { seconds: f64, limit: f64 },
    Busy,
    Internal(anyhow::Error),
}

impl std::fmt::Display for ServiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest(m) => write!(f, "{m}"),
            Self::TooLong { seconds, limit } => {
                write!(f, "audio juda uzun: {seconds:.0} s (ruxsat etilgani {limit:.0} s gacha)")
            }
            Self::Busy => write!(f, "server band: bir vaqtdagi realtime oqimlar chegarasiga yetildi"),
            Self::Internal(_) => write!(f, "ichki xato"),
        }
    }
}

impl From<anyhow::Error> for ServiceError {
    fn from(e: anyhow::Error) -> Self {
        Self::Internal(e)
    }
}

pub type ServiceResult<T> = Result<T, ServiceError>;

pub struct Service {
    pub engine: Arc<Engine>,
    pub decoder: Decoder,
    pub default_head: String,
    pub default_language: String,
    pub default_context_ms: u32,
    pub limits: Limits,
    api_key: Option<String>,
    jobs: Arc<Semaphore>,
    streams: Arc<Semaphore>,
}

/// Realtime oqim va uning ruxsatnomasi (drop bo'lganda joy bo'shaydi).
pub struct StreamSession {
    pub stream: Stream,
    pub max_seconds: f64,
    _permit: OwnedSemaphorePermit,
}

impl Service {
    pub fn new(
        engine: Arc<Engine>,
        decoder: Decoder,
        default_head: String,
        default_language: String,
        default_context_ms: u32,
        limits: Limits,
        api_key: Option<String>,
    ) -> anyhow::Result<Self> {
        engine.options(&default_head, &default_language)?;
        if !engine.meta.context_ms().contains(&default_context_ms) {
            anyhow::bail!("CONTEXT_MS {default_context_ms} qo'llanmaydi ({:?})", engine.meta.context_ms());
        }
        Ok(Self {
            jobs: Arc::new(Semaphore::new(limits.max_concurrency.max(1))),
            streams: Arc::new(Semaphore::new(limits.max_streams.max(1))),
            api_key: api_key.filter(|k| !k.is_empty()),
            engine,
            decoder,
            default_head,
            default_language,
            default_context_ms,
            limits,
        })
    }

    /// `API_KEY` o'rnatilmagan bo'lsa hamma so'rov ruxsat etiladi.
    pub fn authorized(&self, presented: Option<&str>) -> bool {
        let Some(key) = &self.api_key else { return true };
        let Some(given) = presented else { return false };
        // doimiy vaqtli taqqoslash
        given.len() == key.len() && given.bytes().zip(key.bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0
    }

    pub fn options(&self, head: Option<&str>, language: Option<&str>) -> ServiceResult<Options> {
        let head = head.filter(|h| !h.is_empty()).unwrap_or(&self.default_head);
        let language = language.filter(|l| !l.is_empty()).unwrap_or(&self.default_language);
        self.engine.options(head, language).map_err(|e| ServiceError::BadRequest(e.to_string()))
    }

    /// Istalgan formatdagi audio -> matn. `max_seconds` — chaqiruvchining o'z chegarasi (bot uchun).
    pub async fn transcribe_bytes(
        &self,
        bytes: &[u8],
        opts: Options,
        max_seconds: Option<f64>,
    ) -> ServiceResult<Transcript> {
        let wav = self
            .decoder
            .decode(bytes)
            .await
            .map_err(|e| ServiceError::BadRequest(format!("audio o'qilmadi: {e}")))?;
        let seconds = wav.len() as f64 / self.engine.sample_rate() as f64;
        let limit = max_seconds.unwrap_or(self.limits.max_seconds);
        if seconds > limit {
            return Err(ServiceError::TooLong { seconds, limit });
        }
        let _permit = self.jobs.clone().acquire_owned().await.map_err(|e| ServiceError::Internal(e.into()))?;
        let started = Instant::now();
        let engine = Arc::clone(&self.engine);
        let result = tokio::task::spawn_blocking(move || engine.transcribe(&wav, &opts))
            .await
            .map_err(|e| ServiceError::Internal(e.into()))??;
        tracing::info!("audio {:.1} s, ishlov {:.2} s", seconds, started.elapsed().as_secs_f64());
        Ok(result)
    }

    pub fn open_stream(
        &self,
        opts: &Options,
        context_ms: Option<u32>,
        final_pass: Option<bool>,
    ) -> ServiceResult<StreamSession> {
        let permit = self.streams.clone().try_acquire_owned().map_err(|_| ServiceError::Busy)?;
        let final_seconds = if final_pass.unwrap_or(true) { self.limits.final_pass_seconds } else { 0.0 };
        let stream = self
            .engine
            .stream(opts, context_ms.unwrap_or(self.default_context_ms), final_seconds)
            .map_err(|e| ServiceError::BadRequest(e.to_string()))?;
        Ok(StreamSession { stream, max_seconds: self.limits.max_stream_seconds, _permit: permit })
    }
}

/// Oqim ustida og'ir ishni (model) alohida oqimda bajaradi va oqimni qaytaradi.
pub async fn with_stream<T: Send + 'static>(
    mut session: StreamSession,
    f: impl FnOnce(&mut Stream) -> anyhow::Result<T> + Send + 'static,
) -> (StreamSession, ServiceResult<T>) {
    match tokio::task::spawn_blocking(move || {
        let r = f(&mut session.stream);
        (session, r)
    })
    .await
    {
        Ok((session, r)) => (session, r.map_err(ServiceError::Internal)),
        Err(e) => std::panic::resume_unwind(e.into_panic()),
    }
}

impl StreamSession {
    /// Yangi PCM namunalar -> yangi matn. Davomiylik chegarasidan oshsa — xato.
    pub async fn push(self, samples: Vec<f32>) -> (Self, ServiceResult<String>) {
        let limit = self.max_seconds;
        let seconds = self.stream.duration() + samples.len() as f64 / self.stream.sample_rate() as f64;
        if seconds > limit {
            return (self, Err(ServiceError::TooLong { seconds, limit }));
        }
        with_stream(self, move |s| s.push(&samples)).await
    }

    pub async fn finish(self) -> (Self, ServiceResult<String>) {
        with_stream(self, |s| s.finish()).await
    }
}
