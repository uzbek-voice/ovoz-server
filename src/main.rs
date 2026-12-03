//! ovoz — o'zbek tilida nutqni matnga o'girish serveri (GigaAM-Multilingual-v2, ONNX Runtime).

mod audio;
mod bot;
mod engine;
mod features;
mod grpc;
mod http;
mod meta;
mod segment;
mod service;
mod tokenizer;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context as _, Result};
use clap::{Args, Parser, Subcommand};

use crate::audio::Decoder;
use crate::engine::{DeviceChoice, Engine, EngineOptions};
use crate::service::{Limits, Service};

#[derive(Parser)]
#[command(name = "ovoz", version, about = "O'zbek tilida nutqni matnga o'girish: HTTP API, realtime, gRPC, Telegram bot")]
struct Cli {
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    serve: ServeArgs,
    #[command(subcommand)]
    command: Option<Command>,
}

/// Server sozlamalari (buyruqsiz ishga tushirilganda).
#[derive(Args)]
struct ServeArgs {
    /// HTTP API va WebSocket realtime manzili (bo'sh — o'chiq)
    #[arg(long, env = "HTTP_ADDR", default_value = "0.0.0.0:8080")]
    http_addr: String,
    /// gRPC manzili (bo'sh — o'chiq)
    #[arg(long, env = "GRPC_ADDR", default_value = "0.0.0.0:50051")]
    grpc_addr: String,
    /// Telegram bot tokeni: berilsa bot ham ishga tushadi
    #[arg(long, env = "BOT_TOKEN", hide_env_values = true)]
    bot_token: Option<String>,
    /// Bot qabul qiladigan eng uzun audio (soniya)
    #[arg(long, env = "BOT_MAX_SECONDS", default_value_t = 300)]
    bot_max_seconds: u32,
    /// HTTP va gRPC uchun kalit (Authorization: Bearer ...). Bo'sh — kalitsiz
    #[arg(long, env = "API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// Bir vaqtda ishlanadigan fayllar (qolganlari navbatda)
    #[arg(long, env = "MAX_CONCURRENCY", default_value_t = 1)]
    max_concurrency: usize,
    /// Bir vaqtdagi realtime oqimlar
    #[arg(long, env = "MAX_STREAMS", default_value_t = 4)]
    max_streams: usize,
    /// Fayl uchun eng uzun audio (soniya)
    #[arg(long, env = "MAX_SECONDS", default_value_t = 3600)]
    max_seconds: u32,
    /// Realtime oqimning eng uzun davomiyligi (soniya)
    #[arg(long, env = "MAX_STREAM_SECONDS", default_value_t = 3600)]
    max_stream_seconds: u32,
    /// HTTP/gRPC orqali yuboriladigan faylning eng katta hajmi (MB)
    #[arg(long, env = "MAX_UPLOAD_MB", default_value_t = 100)]
    max_upload_mb: usize,
    /// Realtime kechikishi (ms): 160, 320 yoki 640. Kichigi tezroq, kattasi aniqroq
    #[arg(long, env = "CONTEXT_MS", default_value_t = 640)]
    context_ms: u32,
    /// Realtime oxirida audio butun-fayl rejimida qayta o'qiladi (aniqroq yakuniy matn); shundan
    /// uzun oqimlarda — yo'q (soniya, 0 — o'chiq). Audio faqat xotirada turadi
    #[arg(long, env = "FINAL_PASS_SECONDS", default_value_t = 600)]
    final_pass_seconds: u32,
}

#[derive(Args, Clone)]
struct ModelArgs {
    /// Eksport qilingan model papkasi (ovoz.json shu yerda)
    #[arg(long, env = "OVOZ_MODEL_DIR", default_value = "/models", global = true)]
    model_dir: PathBuf,
    /// libonnxruntime.so yo'li
    #[arg(long, env = "ORT_DYLIB_PATH", global = true)]
    ort_library: Option<PathBuf>,
    /// auto, cpu, cuda yoki cuda:N
    #[arg(long, env = "DEVICE", default_value = "auto", global = true)]
    device: DeviceChoice,
    /// CPU oqimlari soni (standart: yadrolar soni, lekin 8 dan oshmaydi)
    #[arg(long, env = "THREADS", global = true)]
    threads: Option<usize>,
    /// Standart til: auto, uz, ru, ... (so'rovda o'zgartirsa bo'ladi)
    #[arg(long, env = "LANGUAGE", default_value = "auto", global = true)]
    language: String,
    /// Standart head: e2e (tinish belgilari va raqamlar bilan) yoki raw
    #[arg(long, env = "HEAD", default_value = "e2e", global = true)]
    head: String,
    /// Vaqtinchalik fayllar papkasi (faqat pipe orqali o'qilmaydigan formatlar uchun)
    #[arg(long, env = "TMP_DIR", global = true)]
    tmp_dir: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Command {
    /// Serverni ishga tushiradi (standart: buyruqsiz ham shu)
    Serve,
    /// Fayl(lar)ni matnga o'giradi
    Transcribe(TranscribeArgs),
    /// Ishlab turgan serverni tekshiradi (Docker HEALTHCHECK): GET /health
    Health,
}

#[derive(Args)]
struct TranscribeArgs {
    files: Vec<PathBuf>,
    /// Har fayl uchun JSON qator: {"id", "text", "duration", "segments"}
    #[arg(long)]
    jsonl: bool,
    /// Realtime yo'lini sinash: faylni 100 ms paketlarda shu kechikish (ms) bilan oqim qiladi
    #[arg(long)]
    stream: Option<u32>,
}

fn load_engine(args: &ModelArgs) -> Result<Arc<Engine>> {
    let started = Instant::now();
    let engine = Engine::load(&EngineOptions {
        model_dir: args.model_dir.clone(),
        ort_library: args.ort_library.clone(),
        device: args.device,
        // 8 dan ko'p oqim gibrid protsessorlarda (P/E yadrolar) sekinlashtiradi: o'lchovda 8 — eng tezi
        threads: args.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get().min(8))),
    })?;
    tracing::info!(device = %engine.device, "model yuklandi: {:.1} s", started.elapsed().as_secs_f64());
    Ok(Arc::new(engine))
}

async fn transcribe(model: &ModelArgs, args: &TranscribeArgs) -> Result<()> {
    let engine = load_engine(model)?;
    let decoder = Decoder { sample_rate: engine.sample_rate(), tmp_dir: model.tmp_dir.clone() };
    let opts = engine.options(&model.head, &model.language)?;
    for path in &args.files {
        let bytes = tokio::fs::read(path).await.with_context(|| format!("{} o'qilmadi", path.display()))?;
        let wav = decoder.decode(&bytes).await?;
        let started = Instant::now();
        let (engine, opts, stream) = (Arc::clone(&engine), opts.clone(), args.stream);
        let result = tokio::task::spawn_blocking(move || -> Result<engine::Transcript> {
            match stream {
                None => engine.transcribe(&wav, &opts),
                Some(ms) => {
                    let mut s = engine.stream(&opts, ms, 0.0)?;
                    let packet = engine.sample_rate() as usize / 10;
                    for chunk in wav.chunks(packet) {
                        s.push(chunk)?;
                    }
                    s.finish()?;
                    let text = s.text().trim().to_string();
                    let duration = s.duration();
                    Ok(engine::Transcript { text: text.clone(), duration, segments: vec![engine::Segment { start: 0.0, end: duration, text }] })
                }
            }
        })
        .await??;
        let elapsed = started.elapsed().as_secs_f64();
        let id = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if args.jsonl {
            let line = serde_json::json!({
                "id": id, "text": result.text, "duration": result.duration,
                "segments": result.segments, "seconds": elapsed,
            });
            println!("{line}");
        } else {
            eprintln!("{id}: {:.1} s audio, {:.2} s", result.duration, elapsed);
            println!("{}", result.text);
        }
    }
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = term => {}
    }
}

async fn serve(model: &ModelArgs, args: &ServeArgs) -> Result<()> {
    let engine = load_engine(model)?;
    let decoder = Decoder { sample_rate: engine.sample_rate(), tmp_dir: model.tmp_dir.clone() };
    let limits = Limits {
        max_concurrency: args.max_concurrency,
        max_streams: args.max_streams,
        max_seconds: args.max_seconds as f64,
        max_stream_seconds: args.max_stream_seconds as f64,
        final_pass_seconds: args.final_pass_seconds as f64,
    };
    let svc = Arc::new(Service::new(
        engine,
        decoder,
        model.head.clone(),
        model.language.clone(),
        args.context_ms,
        limits,
        args.api_key.clone(),
    )?);
    let max_bytes = args.max_upload_mb * 1024 * 1024;
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let stopped = move || {
        let mut rx = stop_rx.clone();
        async move {
            let _ = rx.wait_for(|v| *v).await;
        }
    };
    let mut tasks = tokio::task::JoinSet::new();
    if !args.http_addr.trim().is_empty() {
        let listener = tokio::net::TcpListener::bind(args.http_addr.trim())
            .await
            .with_context(|| format!("HTTP_ADDR {} band yoki noto'g'ri", args.http_addr))?;
        tracing::info!("HTTP API va realtime: {}", listener.local_addr()?);
        let app = http::router(Arc::clone(&svc), max_bytes);
        let stop = stopped();
        tasks.spawn(async move {
            axum::serve(listener, app).with_graceful_shutdown(stop).await.context("HTTP server")
        });
    }
    if !args.grpc_addr.trim().is_empty() {
        let addr = args.grpc_addr.trim().parse().with_context(|| format!("GRPC_ADDR {} noto'g'ri", args.grpc_addr))?;
        tasks.spawn(grpc::serve(addr, Arc::clone(&svc), max_bytes, stopped()));
    }
    if let Some(token) = args.bot_token.clone().filter(|t| !t.trim().is_empty()) {
        let (svc, max) = (Arc::clone(&svc), args.bot_max_seconds);
        tasks.spawn(async move { bot::run(token, max, svc).await.context("Telegram bot") });
    }
    if tasks.is_empty() {
        anyhow::bail!("hech narsa yoqilmagan: HTTP_ADDR, GRPC_ADDR yoki BOT_TOKEN kerak");
    }
    tokio::select! {
        done = tasks.join_next() => {
            if let Some(result) = done {
                result??;
            }
        }
        _ = shutdown_signal() => tracing::info!("to'xtatilmoqda"),
    }
    let _ = stop_tx.send(true);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while tasks.join_next().await.is_some() {}
    })
    .await;
    Ok(())
}

/// Modelni yuklamasdan, HTTP_ADDR dagi `/health` 200 qaytarishini tekshiradi.
async fn health(args: &ServeArgs) -> Result<()> {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    let addr = args.http_addr.trim();
    if addr.is_empty() {
        return Ok(());
    }
    let port = addr.rsplit(':').next().unwrap_or("8080");
    let mut conn = tokio::time::timeout(
        std::time::Duration::from_secs(3),
        tokio::net::TcpStream::connect(format!("127.0.0.1:{port}")),
    )
    .await??;
    conn.write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n").await?;
    let mut head = [0u8; 16];
    let n = conn.read(&mut head).await?;
    let status = String::from_utf8_lossy(&head[..n]);
    anyhow::ensure!(status.split_whitespace().nth(1) == Some("200"), "health: {}", status.trim());
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,ort=warn".into()))
        .with_writer(std::io::stderr)
        .init();
    let cli = Cli::parse();
    match &cli.command {
        Some(Command::Transcribe(args)) => transcribe(&cli.model, args).await,
        Some(Command::Health) => health(&cli.serve).await,
        Some(Command::Serve) | None => serve(&cli.model, &cli.serve).await,
    }
}
