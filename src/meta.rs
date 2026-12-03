//! `ovoz.json`: eksport skripti yozadigan model sozlamalari (export/export_onnx.py).

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context as _, Result, bail};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct StateSpec {
    pub shape: Vec<i64>,
    pub dtype: String,
}

impl StateSpec {
    pub fn len(&self) -> usize {
        self.shape.iter().product::<i64>() as usize
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Graph {
    pub file: String,
    #[serde(default)]
    pub states: Vec<StateSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamContext {
    pub future_context_ms: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HeadMeta {
    pub blank: u32,
    pub pred_hidden: usize,
    pub pred_layers: usize,
    pub max_symbols: usize,
    pub tokenizer: String,
    pub decoder: String,
    pub joint: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VadMeta {
    pub file: String,
    pub window_sec: f64,
    pub subsampling_factor: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Meta {
    pub model: String,
    pub revision: String,
    pub sample_rate: u32,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub subsampling_factor: usize,
    pub frame_shift_ms: f64,
    pub encoder_dim: usize,
    pub contexts: Vec<StreamContext>,
    pub languages: Vec<String>,
    pub language_slots: usize,
    pub heads: BTreeMap<String, HeadMeta>,
    pub frontend: Graph,
    pub step: Graph,
    pub vad: VadMeta,
}

impl Meta {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("ovoz.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("{} o'qilmadi (model papkasi to'g'rimi?)", path.display()))?;
        let meta: Meta = serde_json::from_str(&text).with_context(|| format!("{} buzilgan", path.display()))?;
        if meta.win_length != meta.n_fft {
            bail!("win_length != n_fft qo'llanmaydi");
        }
        for spec in meta.frontend.states.iter().chain(&meta.step.states) {
            if spec.dtype != "float32" {
                bail!("faqat float32 holatlar qo'llanadi, {} berilgan", spec.dtype);
            }
        }
        Ok(meta)
    }

    /// Realtime uchun ruxsat etilgan kechikishlar (ms), o'sish tartibida.
    pub fn context_ms(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.contexts.iter().map(|c| c.future_context_ms).collect();
        v.sort_unstable();
        v
    }
}
