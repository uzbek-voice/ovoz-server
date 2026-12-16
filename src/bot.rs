//! Telegram bot: ovozli xabar -> matn. Matnlar va qoidalar ovoz-bot (Python) bilan bir xil.
//!
//! Audio Telegram'dan xotiraga yuklanadi (diskka yozilmaydi) va natijadan keyin tashlanadi.
//! Loglarga faqat audio uzunligi va ishlov vaqti yoziladi: matn, foydalanuvchi ID'si yo'q.

use std::sync::Arc;
use std::time::{Duration, Instant};

use teloxide::net::Download as _;
use teloxide::prelude::*;
use teloxide::types::{ChatAction, FileId, FileMeta, Me, ParseMode, ReplyParameters};
use teloxide::{ApiError, RequestError};

use crate::service::{Service, ServiceError};

const TELEGRAM_LIMIT: usize = 4000;
/// Telegram botlari 20 MB dan katta faylni yuklab ololmaydi
const MAX_FILE_BYTES: u32 = 20 * 1024 * 1024;

const START: &str = "Assalomu alaykum! Menga <b>ovozli xabar</b> yoki <b>audio fayl</b> yuboring — \
uni o'zbekcha matnga aylantirib beraman.\n\n\
🔒 Ovozingiz ham, matn ham <b>saqlanmaydi</b>: audio matnga o'girilgandan keyin darhol o'chiriladi.\n\n\
Bu <b>uzbek-voice</b> loyihasining ochiq va bepul boti.";
const SEND_VOICE: &str = "Ovozli xabar yoki audio fayl yuboring 🎙";
const TOO_BIG: &str = "Fayl juda katta (20 MB dan oshmasligi kerak).";
const EMPTY: &str = "Nutq topilmadi 🤷";
const ERROR: &str = "Xatolik yuz berdi, birozdan keyin qayta urinib ko'ring.";

fn help(max_minutes: u32) -> String {
    format!(
        "Ovozli xabar yoki audio fayl yuboring — matnini qaytaraman.\n\
         Maksimal uzunlik: {max_minutes} daqiqa, hajmi 20 MB gacha.\n\
         Ovozingiz va matn saqlanmaydi."
    )
}

fn too_long(max_minutes: u32) -> String {
    format!("Audio juda uzun. Hozircha {max_minutes} daqiqagacha audio qabul qilinadi.")
}

/// Uzun matnni Telegram chekloviga sig'adigan bo'laklarga bo'ladi (iloji bo'lsa so'z chegarasida).
pub fn split_message(text: &str, limit: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut text = text.trim();
    while text.chars().count() > limit {
        let byte_limit = text.char_indices().nth(limit).map_or(text.len(), |(i, _)| i);
        let cut = text[..byte_limit].rfind(' ').filter(|&c| c > 0).unwrap_or(byte_limit);
        chunks.push(text[..cut].trim_end().to_string());
        text = text[cut..].trim_start();
    }
    if !text.is_empty() {
        chunks.push(text.to_string());
    }
    chunks
}

struct BotState {
    svc: Arc<Service>,
    max_seconds: u32,
    /// Faqat fayl yuklash uchun: kutish vaqti uzunroq ([`file_client`])
    files: Bot,
}

/// Birinchi qayta urinishgacha kutish; har safar ikki barobar, eng ko'pi [`RETRY_MAX`]
const RETRY_FIRST: Duration = Duration::from_secs(5);
const RETRY_MAX: Duration = Duration::from_secs(300);

/// Bitta yuklash urinishining eng uzun vaqti (20 MB uchun ~170 KB/s yetarli)
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(120);
/// Shuncha vaqt bironta bayt kelmasa, ulanish uzilgan hisoblanadi
const DOWNLOAD_STALL: Duration = Duration::from_secs(20);
const DOWNLOAD_ATTEMPTS: u32 = 3;

/// teloxide'ning standart mijozi butun so'rovga 17 s beradi: sekin tarmoqda videoxabar (bir necha MB)
/// ulgurmaydi. Uzun kutish faqat fayllarga: qolgan so'rovlar (getUpdates) uchun 17 s to'g'ri.
fn file_client(token: &str) -> anyhow::Result<Bot> {
    let client = teloxide::net::default_reqwest_settings()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(DOWNLOAD_STALL)
        .timeout(DOWNLOAD_TIMEOUT)
        .build()?;
    Ok(Bot::with_client(token, client))
}

pub async fn run(token: String, max_seconds: u32, svc: Arc<Service>) -> anyhow::Result<()> {
    let files = file_client(&token)?;
    let bot = Bot::new(token);
    let me = connect(&bot).await?;
    tracing::info!("Telegram bot: @{}", me.username());
    let state = Arc::new(BotState { svc, max_seconds, files });
    let handler = Update::filter_message().endpoint(on_message);
    Dispatcher::builder(bot, handler)
        .dependencies(dptree::deps![state])
        .default_handler(|_| async {})
        .build()
        .dispatch()
        .await;
    Ok(())
}

/// Telegram'ga ulanadi. Tarmoq xatosida (Telegram yoki DNS vaqtincha ochilmasa) to'xtamasdan qayta
/// urinadi, shuning uchun HTTP va gRPC bu vaqtda ishlashda davom etadi. Faqat token noto'g'ri bo'lsa
/// xato qaytaradi: bu sozlama xatosi, qayta urinish yordam bermaydi.
async fn connect(bot: &Bot) -> anyhow::Result<Me> {
    let mut delay = RETRY_FIRST;
    loop {
        match bot.get_me().await {
            Ok(me) => return Ok(me),
            Err(RequestError::Api(ApiError::InvalidToken)) => anyhow::bail!("BOT_TOKEN noto'g'ri"),
            Err(err) => {
                // teloxide xato matnida tokenni yashiradi
                tracing::warn!("Telegram'ga ulanib bo'lmadi, {} s dan keyin qayta urinish: {err}", delay.as_secs());
                tokio::time::sleep(delay).await;
                delay = (delay * 2).min(RETRY_MAX);
            }
        }
    }
}

async fn on_message(bot: Bot, msg: Message, st: Arc<BotState>) -> ResponseResult<()> {
    let max_minutes = st.max_seconds / 60;
    if let Some(text) = msg.text() {
        let command = text.split_whitespace().next().unwrap_or("").split('@').next().unwrap_or("");
        let reply = match command {
            "/start" => START.to_string(),
            "/yordam" | "/help" => help(max_minutes),
            _ => SEND_VOICE.to_string(),
        };
        bot.send_message(msg.chat.id, reply).parse_mode(ParseMode::Html).await?;
        return Ok(());
    }
    let media: Option<(&FileMeta, u32)> = msg
        .voice()
        .map(|v| (&v.file, v.duration.seconds()))
        .or_else(|| msg.audio().map(|a| (&a.file, a.duration.seconds())))
        .or_else(|| msg.video_note().map(|v| (&v.file, v.duration.seconds())));
    let Some((file, duration)) = media else {
        bot.send_message(msg.chat.id, SEND_VOICE).await?;
        return Ok(());
    };
    let reply = |text: String| bot.send_message(msg.chat.id, text).reply_parameters(ReplyParameters::new(msg.id));
    if duration > st.max_seconds {
        reply(too_long(max_minutes)).await?;
        return Ok(());
    }
    if file.size > MAX_FILE_BYTES {
        reply(TOO_BIG.to_string()).await?;
        return Ok(());
    }
    bot.send_chat_action(msg.chat.id, ChatAction::Typing).await?;
    let started = Instant::now();
    match transcribe(&st, file).await {
        Ok(text) => {
            tracing::info!("bot: audio {duration} s, ishlov {:.1} s", started.elapsed().as_secs_f64());
            let chunks = split_message(&text, TELEGRAM_LIMIT);
            if chunks.is_empty() {
                reply(EMPTY.to_string()).await?;
            }
            for chunk in chunks {
                reply(chunk).await?;
            }
        }
        Err(ServiceError::TooLong { .. }) => {
            reply(too_long(max_minutes)).await?;
        }
        Err(e) => {
            let kind = match &e {
                ServiceError::BadRequest(_) => "audio o'qilmadi",
                ServiceError::Busy => "band",
                _ => "ichki xato",
            };
            // sababda matn yoki foydalanuvchi ma'lumoti yo'q, tokenni teloxide yashiradi
            match &e {
                ServiceError::Internal(err) => tracing::warn!("bot: xato ({kind}): {err:#}"),
                _ => tracing::warn!("bot: xato ({kind})"),
            }
            reply(ERROR.to_string()).await?;
        }
    }
    Ok(())
}

async fn transcribe(st: &BotState, file: &FileMeta) -> Result<String, ServiceError> {
    let audio = download(&st.files, &file.id).await.map_err(ServiceError::Internal)?;
    let opts = st.svc.options(None, None)?;
    let result = st.svc.transcribe_bytes(&audio, opts, Some(st.max_seconds as f64)).await;
    drop(audio);
    Ok(result?.text)
}

/// Faylni xotiraga yuklaydi; tarmoq xatosida boshidan qayta urinadi.
async fn download(bot: &Bot, id: &FileId) -> anyhow::Result<Vec<u8>> {
    let mut attempt = 1;
    loop {
        let err = match try_download(bot, id).await {
            Ok(audio) => return Ok(audio),
            // Telegram'ning o'zi rad etdi (masalan, fayl eskirgan): qayta urinish yordam bermaydi
            Err(err) if matches!(err.downcast_ref(), Some(RequestError::Api(_))) => return Err(err),
            Err(err) => err.context(format!("Telegram'dan yuklab olinmadi, {attempt}/{DOWNLOAD_ATTEMPTS}-urinish")),
        };
        if attempt == DOWNLOAD_ATTEMPTS {
            return Err(err);
        }
        tracing::warn!("bot: {err:#}");
        tokio::time::sleep(Duration::from_secs(u64::from(attempt))).await;
        attempt += 1;
    }
}

async fn try_download(bot: &Bot, id: &FileId) -> anyhow::Result<Vec<u8>> {
    let info = bot.get_file(id.clone()).await?;
    let mut audio = Vec::with_capacity(info.meta.size as usize);
    bot.download_file(&info.path, &mut audio).await?;
    Ok(audio)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn split_like_python() {
        assert_eq!(split_message("salom dunyo", 100), vec!["salom dunyo"]);
        let words = vec!["soʻz"; 500].join(" ");
        let chunks = split_message(&words, 100);
        assert!(chunks.iter().all(|c| c.chars().count() <= 100));
        assert_eq!(chunks.join(" "), words);
        let x = "x".repeat(250);
        assert_eq!(split_message(&x, 100), vec!["x".repeat(100), "x".repeat(100), "x".repeat(50)]);
        assert!(split_message("   ", 100).is_empty());
    }

    /// Soxta Telegram: getFile'ga javob beradi; faylning birinchi `broken` ta yuklanishi yarmida uziladi,
    /// qolganlarida ikkinchi yarmi `pause` dan keyin keladi. Yuklashlar soni `served` da.
    async fn fake_telegram(body: &'static [u8], broken: usize, pause: Duration) -> (Bot, Arc<AtomicUsize>) {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let served = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&served);
        tokio::spawn(async move {
            while let Ok((mut conn, _)) = listener.accept().await {
                let count = Arc::clone(&count);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let n = conn.read(&mut buf).await.unwrap();
                    let head = |len: usize| format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n");
                    if !String::from_utf8_lossy(&buf[..n]).contains("/file/bot") {
                        let json = r#"{"ok":true,"result":{"file_id":"f","file_unique_id":"u","file_size":8,"file_path":"v.mp4"}}"#;
                        conn.write_all((head(json.len()) + json).as_bytes()).await.unwrap();
                        return;
                    }
                    let (first, second) = body.split_at(body.len() / 2);
                    conn.write_all(head(body.len()).as_bytes()).await.unwrap();
                    conn.write_all(first).await.unwrap();
                    if count.fetch_add(1, Ordering::SeqCst) >= broken {
                        tokio::time::sleep(pause).await;
                        conn.write_all(second).await.unwrap();
                    }
                });
            }
        });
        (file_client("1:sir").unwrap().set_api_url(url.parse().unwrap()), served)
    }

    #[tokio::test]
    async fn download_retries_from_start() {
        let (bot, served) = fake_telegram(b"abcdefgh", 1, Duration::ZERO).await;
        assert_eq!(download(&bot, &FileId("f".into())).await.unwrap(), b"abcdefgh");
        assert_eq!(served.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn download_gives_up_without_leaking_token() {
        let (bot, served) = fake_telegram(b"abcdefgh", usize::MAX, Duration::ZERO).await;
        let err = format!("{:#}", download(&bot, &FileId("f".into())).await.unwrap_err());
        assert_eq!(served.load(Ordering::SeqCst), DOWNLOAD_ATTEMPTS as usize);
        assert!(err.contains("yuklab olinmadi") && !err.contains("sir"), "{err}");
    }

    /// teloxide'ning standart 17 s chegarasidan uzoq davom etadigan yuklash ham tugashi kerak
    #[tokio::test]
    #[ignore = "18 s davom etadi"]
    async fn download_survives_slow_network() {
        let (bot, served) = fake_telegram(b"abcdefgh", 0, Duration::from_secs(18)).await;
        assert_eq!(download(&bot, &FileId("f".into())).await.unwrap(), b"abcdefgh");
        assert_eq!(served.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn start_mentions_no_storage() {
        assert!(START.contains("saqlanmaydi"));
    }
}
