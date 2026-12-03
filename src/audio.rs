//! Istalgan audio/video formatni 16 kHz mono f32 ga o'giradi (ffmpeg).
//!
//! Maxfiylik: audio avval ffmpeg'ga pipe orqali beriladi — diskka hech narsa yozilmaydi. Ba'zi
//! konteynerlar (masalan, moov atomi oxirida bo'lgan m4a/mp4) faqat fayldan o'qiladi: shunda audio
//! `TMP_DIR` dagi vaqtinchalik faylga yoziladi va natija olingach (xato bo'lsa ham) o'chiriladi.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{Context as _, Result, bail};
use tokio::io::AsyncWriteExt as _;
use tokio::process::Command;

#[derive(Debug, Clone)]
pub struct Decoder {
    pub sample_rate: u32,
    pub tmp_dir: Option<PathBuf>,
}

impl Decoder {
    fn command(&self, input: &str) -> Command {
        let mut cmd = Command::new("ffmpeg");
        // -xerror: demux xatosida ffmpeg 0 kod bilan bo'sh natija qaytarmasin
        cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-threads", "0", "-i", input])
            .args(["-vn", "-f", "f32le", "-ac", "1", "-acodec", "pcm_f32le", "-ar"])
            .arg(self.sample_rate.to_string())
            .arg("pipe:1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        cmd
    }

    pub async fn decode(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        if bytes.is_empty() {
            bail!("audio bo'sh");
        }
        match self.decode_pipe(bytes).await {
            Ok(samples) => Ok(samples),
            // pipe'da o'qilmagan formatni fayldan qayta urinamiz; xatosi — fayldagi urinishniki
            Err(_) => self.decode_file(bytes).await,
        }
    }

    async fn decode_pipe(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        let mut child = self.command("pipe:0").stdin(Stdio::piped()).spawn().context("ffmpeg topilmadi")?;
        let mut stdin = child.stdin.take().context("ffmpeg stdin")?;
        let data = bytes.to_vec();
        let writer = tokio::spawn(async move {
            // ffmpeg kerakli qismini o'qib bo'lgach pipe'ni yopishi mumkin: bu xato emas
            let _ = stdin.write_all(&data).await;
            drop(stdin);
        });
        let out = child.wait_with_output().await?;
        let _ = writer.await;
        samples(out)
    }

    async fn decode_file(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        let mut builder = tempfile::Builder::new();
        builder.prefix("ovoz-");
        // NamedTempFile drop bo'lganda fayl o'chiriladi (xato yoki panic bo'lsa ham)
        let mut file = match &self.tmp_dir {
            Some(dir) => builder.tempfile_in(dir),
            None => builder.tempfile(),
        }
        .context("vaqtinchalik fayl yaratilmadi")?;
        file.write_all(bytes)?;
        file.flush()?;
        let out = self.command(&path_arg(file.path())).stdin(Stdio::null()).output().await?;
        drop(file);
        samples(out)
    }
}

fn path_arg(path: &Path) -> String {
    format!("file:{}", path.display())
}

fn samples(out: std::process::Output) -> Result<Vec<f32>> {
    let err = String::from_utf8_lossy(&out.stderr);
    // Ba'zi xatolarda (masalan, pipe'dan o'qib bo'lmaydigan m4a) ffmpeg baribir 0 qaytaradi
    if !out.status.success() || (out.stdout.is_empty() && !err.trim().is_empty()) {
        bail!("ffmpeg: {}", err.lines().last().unwrap_or("noma'lum xato").trim());
    }
    Ok(pcm_f32(&out.stdout))
}

/// Realtime audio formati (16 kHz mono).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    PcmS16,
    PcmF32,
}

impl std::str::FromStr for Encoding {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "pcm_s16le" | "s16le" | "pcm16" => Ok(Self::PcmS16),
            "pcm_f32le" | "f32le" | "float32" => Ok(Self::PcmF32),
            other => Err(format!("noma'lum audio formati: {other} (pcm_s16le yoki pcm_f32le)")),
        }
    }
}

/// Paketlar namuna o'rtasida bo'linib kelsa ham to'g'ri o'qiydigan PCM bufer.
pub struct PcmBuffer {
    encoding: Encoding,
    carry: Vec<u8>,
}

impl PcmBuffer {
    pub fn new(encoding: Encoding) -> Self {
        Self { encoding, carry: Vec::new() }
    }

    pub fn push(&mut self, bytes: &[u8]) -> Vec<f32> {
        let width = match self.encoding {
            Encoding::PcmS16 => 2,
            Encoding::PcmF32 => 4,
        };
        self.carry.extend_from_slice(bytes);
        let whole = self.carry.len() / width * width;
        let out = match self.encoding {
            Encoding::PcmS16 => pcm_s16(&self.carry[..whole]),
            Encoding::PcmF32 => pcm_f32(&self.carry[..whole]),
        };
        self.carry.drain(..whole);
        out
    }
}

/// Little-endian f32 PCM.
pub fn pcm_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// Little-endian s16 PCM -> [-1, 1].
pub fn pcm_s16(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32768.0).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm_conversions() {
        assert_eq!(pcm_s16(&[0x00, 0x80, 0xff, 0x7f]), vec![-1.0, 32767.0 / 32768.0]);
        assert_eq!(pcm_f32(&1.5f32.to_le_bytes()), vec![1.5]);
        // to'liq bo'lmagan oxirgi namuna tashlanadi
        assert_eq!(pcm_s16(&[0, 0, 1]).len(), 1);
    }

    #[test]
    fn buffer_keeps_split_samples() {
        let mut b = PcmBuffer::new(Encoding::PcmS16);
        assert!(b.push(&[0x00]).is_empty());
        assert_eq!(b.push(&[0x80, 0x00]), vec![-1.0]);
        assert_eq!(b.push(&[0x40]), vec![0.5]);
    }
}
