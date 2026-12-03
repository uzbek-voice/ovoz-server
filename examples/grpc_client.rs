//! gRPC mijozi namunasi (ffmpeg kerak).
//!
//!     cargo run --release --example grpc_client -- http://127.0.0.1:50051 file   audio.ogg
//!     cargo run --release --example grpc_client -- http://127.0.0.1:50051 stream audio.ogg [context_ms] [--paced] [--no-final-pass]
//!
//! `stream`: audio 100 ms PCM paketlarda yuboriladi (`--paced` — real vaqt tezligida), har yangi
//! matn bo'lagi kelishi bilan chiqariladi. `API_KEY` o'zgaruvchisi bo'lsa, so'rovga qo'shiladi.

use std::time::{Duration, Instant};

use tonic::Request;
use tonic::metadata::MetadataValue;

pub mod pb {
    tonic::include_proto!("ovoz.v1");
}

use pb::speech_client::SpeechClient;
use pb::streaming_recognize_request::Request as StreamRequest;

fn with_key<T>(mut req: Request<T>) -> anyhow::Result<Request<T>> {
    if let Ok(key) = std::env::var("API_KEY")
        && !key.is_empty()
    {
        req.metadata_mut().insert("authorization", MetadataValue::try_from(format!("Bearer {key}"))?);
    }
    Ok(req)
}

/// Istalgan audio -> 16 kHz mono s16le.
fn pcm(path: &str) -> anyhow::Result<Vec<u8>> {
    let out = std::process::Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"])
        .output()?;
    anyhow::ensure!(out.status.success(), "ffmpeg: {}", String::from_utf8_lossy(&out.stderr));
    Ok(out.stdout)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let paced = args.iter().any(|a| a == "--paced");
    let no_final = args.iter().any(|a| a == "--no-final-pass");
    let args: Vec<&str> = args.iter().map(String::as_str).filter(|a| !a.starts_with("--")).collect();
    let [addr, mode, path, rest @ ..] = args.as_slice() else {
        anyhow::bail!("ishlatilishi: grpc_client <manzil> file|stream <audio> [context_ms] [--paced]");
    };
    let mut client = SpeechClient::connect(addr.to_string())
        .await?
        .max_decoding_message_size(64 << 20)
        .max_encoding_message_size(64 << 20);
    let config = pb::RecognitionConfig { language: "auto".into(), head: "e2e".into() };

    match *mode {
        "file" => {
            let audio = std::fs::read(path)?;
            let started = Instant::now();
            let res = client.recognize(with_key(Request::new(pb::RecognizeRequest { audio, config: Some(config) }))?).await?;
            let r = res.into_inner();
            eprintln!("{:.1} s audio, {:.2} s", r.duration, started.elapsed().as_secs_f64());
            for s in &r.segments {
                eprintln!("  [{:.1}-{:.1}] {}", s.start, s.end, s.text);
            }
            println!("{}", r.text);
        }
        "stream" => {
            let context_ms = rest.first().map(|v| v.parse()).transpose()?.unwrap_or(0);
            let data = pcm(path)?;
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            tx.send(pb::StreamingRecognizeRequest {
                request: Some(StreamRequest::StreamingConfig(pb::StreamingConfig {
                    config: Some(config),
                    encoding: pb::AudioEncoding::PcmS16le as i32,
                    context_ms,
                    disable_final_pass: no_final,
                })),
            })
            .await?;
            let started = Instant::now();
            tokio::spawn(async move {
                for (i, chunk) in data.chunks(3200).enumerate() {
                    if paced {
                        tokio::time::sleep_until((started + Duration::from_millis(100 * i as u64)).into()).await;
                    }
                    let msg = pb::StreamingRecognizeRequest { request: Some(StreamRequest::Audio(chunk.to_vec())) };
                    if tx.send(msg).await.is_err() {
                        break;
                    }
                }
            });
            let req = with_key(Request::new(tokio_stream::wrappers::ReceiverStream::new(rx)))?;
            let mut responses = client.streaming_recognize(req).await?.into_inner();
            while let Some(r) = responses.message().await? {
                let t = started.elapsed().as_secs_f64();
                if r.is_final {
                    let how = if r.final_pass { "butun-fayl rejimida qayta o'qilgan" } else { "streaming" };
                    eprintln!("\n[{t:.2} s] yakuniy, {how} ({:.1} s audio)", r.duration);
                    println!("{}", r.text);
                } else {
                    eprintln!("[{t:.2} s, audio {:.1} s] {}", r.duration, r.delta);
                }
            }
        }
        other => anyhow::bail!("noma'lum rejim: {other} (file yoki stream)"),
    }
    Ok(())
}
