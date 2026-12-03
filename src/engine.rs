//! GigaAM-Multilingual-v2 ONNX dvigateli. Modelning Python'dagi ONNX yo'li (`OnnxGigaAMStreaming`,
//! `_Encoder.forward_many`, `RNNTGreedyDecoding.decode`) bilan bir xil hisob:
//!
//! * realtime: `stream_frontend` + `stream_step` (160/320/640 ms chunk, cache bilan);
//! * fayl: xuddi shu graflar bitta to'liq chunk bilan (`context_frames=-1`), 30 s dan uzun audio
//!   VAD bilan bo'laklanadi.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::{Context as _, Result, anyhow, bail};
use ort::environment::Environment;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;

use crate::features::{Mel, to_channels_first};
use crate::meta::{HeadMeta, Meta};
use crate::segment::{self, SegmentOptions};
use crate::tokenizer::Tokenizer;

/// Bitta so'rovda (to'g'ridan-to'g'ri) ishlanadigan eng uzun audio; uzunrog'i VAD bilan bo'linadi.
pub const SHORT_LIMIT_SEC: f64 = 30.0;
const JOINT_WINDOW: usize = 8;
const VAD_BATCH: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceChoice {
    Auto,
    Cpu,
    Cuda(i32),
}

impl FromStr for DeviceChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" | "gpu" => Ok(Self::Cuda(0)),
            other => other
                .strip_prefix("cuda:")
                .and_then(|n| n.parse().ok())
                .map(Self::Cuda)
                .ok_or_else(|| format!("DEVICE: auto, cpu, cuda yoki cuda:N bo'lishi kerak ({s})")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda(i32),
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => write!(f, "cpu"),
            Self::Cuda(id) => write!(f, "cuda:{id}"),
        }
    }
}

pub struct EngineOptions {
    pub model_dir: PathBuf,
    pub ort_library: Option<PathBuf>,
    pub device: DeviceChoice,
    pub threads: usize,
}

/// Bo'lak: vaqt (soniya) va matn.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Transcript {
    pub text: String,
    pub duration: f64,
    pub segments: Vec<Segment>,
}

/// Bitta so'rov sozlamalari.
#[derive(Debug, Clone)]
pub struct Options {
    pub head: String,
    pub language: Vec<f32>,
}

/// Encoder chiqishi: `[frames][dim]`.
pub struct Encoded {
    pub frames: usize,
    pub dim: usize,
    pub data: Vec<f32>,
}

pub struct EncoderState {
    pending: Vec<f32>,
    front: Vec<Vec<f32>>,
    caches: Vec<Vec<f32>>,
    position: i64,
    valid: i64,
}

/// Prediction tarmog'i LSTM holati: (h, c).
type LstmState = (Vec<f32>, Vec<f32>);

#[derive(Default, Clone)]
pub struct DecoderState {
    previous: Option<i64>,
    hidden: Option<LstmState>,
    prediction: Option<Vec<f32>>,
    prediction_hidden: Option<LstmState>,
    pub tokens: Vec<u32>,
    pub frames: Vec<usize>,
    frame_offset: usize,
}

pub struct Head {
    pub meta: HeadMeta,
    pub tokenizer: Tokenizer,
    decoder: Mutex<Session>,
    joint: Mutex<Session>,
}

pub struct Engine {
    pub meta: Meta,
    pub device: Device,
    mel: Mel,
    frontend: Mutex<Session>,
    step: Mutex<Session>,
    vad: Mutex<Session>,
    heads: BTreeMap<String, Head>,
    _env: Environment,
}

fn lock(m: &Mutex<Session>) -> MutexGuard<'_, Session> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn ort_err<E: fmt::Display>(e: E) -> anyhow::Error {
    anyhow!("ONNX Runtime: {e}")
}

fn tensor_f32(shape: &[i64], data: Vec<f32>) -> Result<SessionInputValue<'static>> {
    Ok(Tensor::from_array((shape.to_vec(), data)).map_err(ort_err)?.into())
}

fn tensor_i64(shape: &[i64], data: Vec<i64>) -> Result<SessionInputValue<'static>> {
    Ok(Tensor::from_array((shape.to_vec(), data)).map_err(ort_err)?.into())
}

struct SessionFactory<'a> {
    env: &'a Environment,
    threads: usize,
}

impl SessionFactory<'_> {
    fn open(&self, path: &Path, device: Device, threads: usize) -> Result<Session> {
        let mut builder = Session::builder(self.env)
            .map_err(ort_err)?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(ort_err)?
            .with_intra_threads(threads)
            .map_err(ort_err)?
            .with_inter_threads(1)
            .map_err(ort_err)?;
        if let Device::Cuda(id) = device {
            builder = builder
                .with_execution_providers([ep::CUDA::default().with_device_id(id).build().error_on_failure()])
                .map_err(ort_err)?;
        }
        builder
            .commit_from_file(path)
            .map_err(ort_err)
            .with_context(|| format!("{} ochilmadi", path.display()))
    }
}

impl Engine {
    pub fn load(opts: &EngineOptions) -> Result<Self> {
        let meta = Meta::load(&opts.model_dir)?;
        let dir = &opts.model_dir;
        let env = match &opts.ort_library {
            Some(lib) => ort::init_from(lib)
                .map_err(|e| anyhow!("ONNX Runtime kutubxonasi yuklanmadi ({}): {e}", lib.display()))?,
            None => ort::init(),
        }
        .with_name("ovoz")
        .build()
        .map_err(ort_err)?;
        let factory = SessionFactory { env: &env, threads: opts.threads.max(1) };

        // Katta graf (step) birinchi ochiladi: CUDA ishlamasa, auto rejimda CPU'ga o'tamiz.
        let step_path = dir.join(&meta.step.file);
        let (device, step) = match opts.device {
            DeviceChoice::Cpu => (Device::Cpu, factory.open(&step_path, Device::Cpu, factory.threads)?),
            DeviceChoice::Cuda(id) => {
                let d = Device::Cuda(id);
                (d, factory.open(&step_path, d, factory.threads).context("DEVICE=cuda: GPU ishga tushmadi")?)
            }
            DeviceChoice::Auto => {
                // Kutubxonada CUDA bormi; GPU yo'q bo'lsa sessiya ochilmaydi va CPU'ga o'tamiz
                let cuda = <ep::CUDA as ep::ExecutionProvider>::is_available().unwrap_or(false);
                match cuda.then(|| factory.open(&step_path, Device::Cuda(0), factory.threads)) {
                    Some(Ok(s)) => (Device::Cuda(0), s),
                    Some(Err(e)) => {
                        tracing::warn!("GPU ishlatib bo'lmadi, CPU'da ishlaymiz: {e:#}");
                        (Device::Cpu, factory.open(&step_path, Device::Cpu, factory.threads)?)
                    }
                    None => (Device::Cpu, factory.open(&step_path, Device::Cpu, factory.threads)?),
                }
            }
        };
        let frontend = factory.open(&dir.join(&meta.frontend.file), device, factory.threads)?;
        let vad = factory.open(&dir.join(&meta.vad.file), device, factory.threads)?;
        // Prediction/joint juda kichik: har qadamda chaqiriladi, CPU'da 1 oqim tezroq.
        let mut heads = BTreeMap::new();
        for (name, hm) in &meta.heads {
            heads.insert(
                name.clone(),
                Head {
                    meta: hm.clone(),
                    tokenizer: Tokenizer::load(&dir.join(&hm.tokenizer))?,
                    decoder: Mutex::new(factory.open(&dir.join(&hm.decoder), Device::Cpu, 1)?),
                    joint: Mutex::new(factory.open(&dir.join(&hm.joint), Device::Cpu, 1)?),
                },
            );
        }
        let mel = Mel::new(meta.sample_rate, meta.n_fft, meta.hop_length, meta.n_mels);
        Ok(Self {
            meta,
            device,
            mel,
            frontend: Mutex::new(frontend),
            step: Mutex::new(step),
            vad: Mutex::new(vad),
            heads,
            _env: env,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.meta.sample_rate
    }

    pub fn head_names(&self) -> impl Iterator<Item = &str> {
        self.heads.keys().map(String::as_str)
    }

    pub fn head(&self, name: &str) -> Result<&Head> {
        self.heads.get(name).ok_or_else(|| {
            anyhow!("noma'lum head: {name} ({})", self.heads.keys().cloned().collect::<Vec<_>>().join(", "))
        })
    }

    /// Til tegi -> model kutadigan vektor: `auto`, `uz`, `ru`, ... yoki aralash `uz-ru`.
    pub fn language_vector(&self, tag: &str) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.meta.language_slots];
        let tag = tag.trim().to_ascii_lowercase();
        for code in tag.split(['-', ',']).map(str::trim).filter(|c| !c.is_empty()) {
            let code = if code == "kz" { "kk" } else { code };
            let slot = if code == "auto" {
                0
            } else {
                self.meta.languages.iter().position(|l| l == code).map(|i| i + 1).ok_or_else(|| {
                    anyhow!("noma'lum til: {code} (auto, {})", self.meta.languages.join(", "))
                })?
            };
            v[slot] += 1.0;
        }
        let sum: f32 = v.iter().sum();
        if sum == 0.0 {
            v[0] = 1.0;
        } else {
            v.iter_mut().for_each(|x| *x /= sum);
        }
        Ok(v)
    }

    pub fn options(&self, head: &str, language: &str) -> Result<Options> {
        self.head(head)?;
        Ok(Options { head: head.to_string(), language: self.language_vector(language)? })
    }

    fn encoder_state(&self) -> EncoderState {
        EncoderState {
            pending: Vec::new(),
            front: self.meta.frontend.states.iter().map(|s| vec![0.0; s.len()]).collect(),
            caches: self.meta.step.states.iter().map(|s| vec![0.0; s.len()]).collect(),
            position: 0,
            valid: 0,
        }
    }

    /// Yangi mel freymlarini encoder'dan o'tkazadi. `chunk` — realtime chunk (encoder freymlarida),
    /// `None` — hammasi bitta to'liq chunk.
    fn encode(&self, st: &mut EncoderState, mel: &[f32], chunk: Option<usize>, last: bool, lang: &[f32]) -> Result<Encoded> {
        let n_mels = self.meta.n_mels;
        let factor = self.meta.subsampling_factor;
        let dim = self.meta.encoder_dim;
        st.pending.extend_from_slice(mel);
        let total = st.pending.len() / n_mels;
        let size = chunk.map(|c| c * factor);
        let count = match (last, size) {
            (true, _) => total,
            (false, Some(s)) => total / s * s,
            (false, None) => 0,
        };
        if count == 0 {
            return Ok(Encoded { frames: 0, dim, data: Vec::new() });
        }
        let ready: Vec<f32> = st.pending.drain(..count * n_mels).collect();
        let multiple = size.unwrap_or(factor);
        let physical = count.div_ceil(multiple) * multiple;
        let features = to_channels_first(&ready, n_mels, physical);

        let (pre, pre_shape, pre_len) = {
            let mut inputs: Vec<(Cow<'static, str>, SessionInputValue<'static>)> = vec![
                ("features".into(), tensor_f32(&[1, n_mels as i64, physical as i64], features)?),
                ("feature_lengths".into(), tensor_i64(&[1], vec![count as i64])?),
            ];
            for (i, spec) in self.meta.frontend.states.iter().enumerate() {
                inputs.push((format!("front_{i}").into(), tensor_f32(&spec.shape, std::mem::take(&mut st.front[i]))?));
            }
            let mut session = lock(&self.frontend);
            let out = session.run(inputs).map_err(ort_err)?;
            let (shape, pre) = out["pre_encoded"].try_extract_tensor::<f32>().map_err(ort_err)?;
            let (_, len) = out["encoded_lengths"].try_extract_tensor::<i64>().map_err(ort_err)?;
            for i in 0..st.front.len() {
                let (_, v) = out[format!("next_front_{i}").as_str()].try_extract_tensor::<f32>().map_err(ort_err)?;
                st.front[i] = v.to_vec();
            }
            (pre.to_vec(), shape.iter().copied().collect::<Vec<i64>>(), len[0])
        };

        let mut session = lock(&self.step);
        let names: Vec<String> = session.inputs().iter().map(|o| o.name().to_string()).collect();
        let mut pre = Some(pre);
        let mut inputs: Vec<(Cow<'static, str>, SessionInputValue<'static>)> = Vec::with_capacity(names.len());
        for name in names {
            let value = match name.as_str() {
                "features" => tensor_f32(&pre_shape, pre.take().unwrap_or_default())?,
                "feature_lengths" => tensor_i64(&[1], vec![pre_len])?,
                "context_frames" => tensor_i64(&[1], vec![chunk.map_or(-1, |c| c as i64)])?,
                "position" => tensor_i64(&[1], vec![st.position])?,
                "cache_valid" => tensor_i64(&[1], vec![st.valid])?,
                "language_vector" => tensor_f32(&[1, lang.len() as i64], lang.to_vec())?,
                other => {
                    let i: usize = other
                        .strip_prefix("cache_")
                        .and_then(|n| n.parse().ok())
                        .ok_or_else(|| anyhow!("stream_step: kutilmagan kirish {other}"))?;
                    let spec = &self.meta.step.states[i];
                    tensor_f32(&spec.shape, std::mem::take(&mut st.caches[i]))?
                }
            };
            inputs.push((name.into(), value));
        }
        let out = session.run(inputs).map_err(ort_err)?;
        let (shape, encoded) = out["encoded"].try_extract_tensor::<f32>().map_err(ort_err)?;
        let (_, valid) = out["encoded_lengths"].try_extract_tensor::<i64>().map_err(ort_err)?;
        let (_, position) = out["next_position"].try_extract_tensor::<i64>().map_err(ort_err)?;
        let (_, cache_valid) = out["next_cache_valid"].try_extract_tensor::<i64>().map_err(ort_err)?;
        for i in 0..st.caches.len() {
            let (_, v) = out[format!("next_cache_{i}").as_str()].try_extract_tensor::<f32>().map_err(ort_err)?;
            st.caches[i] = v.to_vec();
        }
        st.position = position[0];
        st.valid = cache_valid[0];
        // [1, dim, F] -> [valid][dim]
        let width = shape[2] as usize;
        let frames = (valid[0].max(0) as usize).min(width);
        let mut data = vec![0f32; frames * dim];
        for t in 0..frames {
            for d in 0..dim {
                data[t * dim + d] = encoded[d * width + t];
            }
        }
        Ok(Encoded { frames, dim, data })
    }

    /// Bitta bo'lak (≤30 s) -> matn.
    fn transcribe_chunk(&self, wav: &[f32], head: &Head, lang: &[f32]) -> Result<String> {
        let mel = self.mel.compute(wav);
        let mut enc_state = self.encoder_state();
        let encoded = self.encode(&mut enc_state, &mel, None, true, lang)?;
        let mut dec = DecoderState::default();
        head.decode(&encoded, &mut dec)?;
        Ok(head.tokenizer.decode(&dec.tokens).trim().to_string())
    }

    /// VAD: har 40 ms uchun nutq ehtimolligi.
    pub fn speech_probs(&self, wav: &[f32]) -> Result<Vec<f32>> {
        let n_mels = self.meta.n_mels;
        let mel = self.mel.compute(wav);
        let frames = mel.len() / n_mels;
        if frames == 0 {
            return Ok(Vec::new());
        }
        let sub = self.meta.vad.subsampling_factor;
        let step_samples = (sub * self.meta.hop_length) as f64;
        let window = (self.meta.vad.window_sec * self.meta.sample_rate as f64 / step_samples).round_ties_even() as usize * sub;
        let (complete, tail) = (frames / window, frames % window);
        let mut probs = Vec::new();
        let mut session = lock(&self.vad);
        let mut run = |start: usize, count: usize, width: usize| -> Result<()> {
            let mut features = Vec::with_capacity(count * n_mels * width);
            for b in 0..count {
                let from = (start + b * width) * n_mels;
                features.extend(to_channels_first(&mel[from..from + width * n_mels], n_mels, width));
            }
            let out = session
                .run(vec![
                    ("features", tensor_f32(&[count as i64, n_mels as i64, width as i64], features)?),
                    ("lengths", tensor_i64(&[count as i64], vec![width as i64; count])?),
                ])
                .map_err(ort_err)?;
            let (_, logits) = out["logits"].try_extract_tensor::<f32>().map_err(ort_err)?;
            probs.extend(logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())));
            Ok(())
        };
        let mut begin = 0;
        while begin < complete {
            let n = VAD_BATCH.min(complete - begin);
            run(begin * window, n, window)?;
            begin += n;
        }
        if tail > 0 {
            run(complete * window, 1, tail)?;
        }
        Ok(probs)
    }

    /// Butun audio (16 kHz mono) -> matn. 30 s gacha to'g'ridan-to'g'ri; uzunrog'i yoki qisqa yo'l
    /// bo'sh qaytargani (pauzali nutq) VAD bilan bo'laklanadi.
    pub fn transcribe(&self, wav: &[f32], opts: &Options) -> Result<Transcript> {
        let head = self.head(&opts.head)?;
        let sr = self.meta.sample_rate as f64;
        let duration = wav.len() as f64 / sr;
        if duration <= SHORT_LIMIT_SEC {
            let text = self.transcribe_chunk(wav, head, &opts.language)?;
            if !text.is_empty() {
                return Ok(Transcript {
                    text: text.clone(),
                    duration,
                    segments: vec![Segment { start: 0.0, end: duration, text }],
                });
            }
        }
        let step_sec = (self.meta.vad.subsampling_factor * self.meta.hop_length) as f64 / sr;
        let probs = self.speech_probs(wav)?;
        let bounds = segment::boundaries(&probs, step_sec, duration, &SegmentOptions::default());
        let mut segments = Vec::with_capacity(bounds.len());
        for (start, end) in bounds {
            let a = ((start * sr).round_ties_even() as usize).min(wav.len());
            let b = ((end * sr).round_ties_even() as usize).min(wav.len());
            let text = self.transcribe_chunk(&wav[a..b.max(a)], head, &opts.language)?;
            segments.push(Segment { start, end, text });
        }
        let text = segments.iter().map(|s| s.text.as_str()).filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" ");
        Ok(Transcript { text, duration, segments })
    }

    /// Realtime oqim. `context_ms` — kelajak konteksti (160/320/640): kichigi tezroq, kattasi aniqroq.
    /// `final_pass_seconds > 0` bo'lsa, shu uzunlikkacha audio xotirada saqlanadi va oqim oxirida
    /// butun-fayl rejimida qayta o'qiladi (aniqroq yakuniy matn). Uzunroq oqimda yakuniy matn — streaming'niki.
    pub fn stream(self: &Arc<Self>, opts: &Options, context_ms: u32, final_pass_seconds: f64) -> Result<Stream> {
        self.head(&opts.head)?;
        let allowed = self.meta.context_ms();
        if !allowed.contains(&context_ms) {
            bail!("context_ms {context_ms} qo'llanmaydi ({allowed:?})");
        }
        Ok(Stream {
            engine: Arc::clone(self),
            head: opts.head.clone(),
            lang: opts.language.clone(),
            chunk: (context_ms as f64 / self.meta.frame_shift_ms).round() as usize,
            wave: Vec::new(),
            enc: self.encoder_state(),
            dec: DecoderState::default(),
            published: String::new(),
            samples: 0,
            finished: false,
            keep: (final_pass_seconds > 0.0).then(Vec::new),
            keep_limit: (final_pass_seconds * self.meta.sample_rate as f64) as usize,
            final_text: None,
        })
    }
}

impl Head {
    fn predict(&self, label: i64, state: Option<&LstmState>) -> Result<(Vec<f32>, LstmState)> {
        let (layers, hidden) = (self.meta.pred_layers, self.meta.pred_hidden);
        let (h, c) = state.cloned().unwrap_or_else(|| (vec![0.0; layers * hidden], vec![0.0; layers * hidden]));
        let shape = [layers as i64, 1, hidden as i64];
        let mut session = lock(&self.decoder);
        let out = session
            .run(vec![
                ("x", tensor_i64(&[1, 1], vec![label])?),
                ("hi", tensor_f32(&shape, h)?),
                ("ci", tensor_f32(&shape, c)?),
            ])
            .map_err(ort_err)?;
        let get = |name: &str| -> Result<Vec<f32>> {
            Ok(out[name].try_extract_tensor::<f32>().map_err(ort_err)?.1.to_vec())
        };
        Ok((get("dec")?, (get("ho")?, get("co")?)))
    }

    /// `window`: `[dim][w]` (ONNX `[1, dim, w]`) -> har bir freym uchun eng ehtimolli token.
    fn joint_labels(&self, window: Vec<f32>, dim: usize, w: usize, prediction: &[f32]) -> Result<Vec<u32>> {
        let mut session = lock(&self.joint);
        let out = session
            .run(vec![
                ("enc", tensor_f32(&[1, dim as i64, w as i64], window)?),
                ("dec", tensor_f32(&[1, prediction.len() as i64, 1], prediction.to_vec())?),
            ])
            .map_err(ort_err)?;
        let (shape, logits) = out["joint"].try_extract_tensor::<f32>().map_err(ort_err)?;
        let vocab = *shape.last().ok_or_else(|| anyhow!("joint: bo'sh shakl"))? as usize;
        Ok(logits
            .chunks(vocab)
            .map(|row| {
                let mut best = 0;
                for (i, &v) in row.iter().enumerate() {
                    if v > row[best] {
                        best = i;
                    }
                }
                best as u32
            })
            .collect())
    }

    /// Greedy RNN-T (8 freymlik oyna bilan), holat chunk'lar orasida saqlanadi.
    pub fn decode(&self, enc: &Encoded, st: &mut DecoderState) -> Result<()> {
        let (t_len, dim) = (enc.frames, enc.dim);
        let blank = self.meta.blank;
        let max_symbols = self.meta.max_symbols;
        let (mut pos, mut repeats) = (0usize, 0usize);
        while max_symbols > 0 && pos < t_len {
            if st.prediction.is_none() {
                let label = st.previous.unwrap_or(blank as i64);
                let state = if st.previous.is_some() { st.hidden.as_ref() } else { None };
                let (g, hid) = self.predict(label, state)?;
                st.prediction = Some(g);
                st.prediction_hidden = Some(hid);
            }
            let mut window = vec![0f32; dim * JOINT_WINDOW];
            for k in 0..JOINT_WINDOW {
                let t = (pos + k).min(t_len - 1);
                for d in 0..dim {
                    window[d * JOINT_WINDOW + k] = enc.data[t * dim + d];
                }
            }
            let labels = self.joint_labels(window, dim, JOINT_WINDOW, st.prediction.as_deref().unwrap_or_default())?;
            let count = JOINT_WINDOW.min(t_len - pos);
            let Some(delta) = labels[..count].iter().position(|&l| l != blank) else {
                pos += count;
                repeats = 0;
                continue;
            };
            let token = labels[delta];
            pos += delta;
            repeats = if delta > 0 { 1 } else { repeats + 1 };
            st.tokens.push(token);
            st.frames.push(pos + st.frame_offset);
            st.previous = Some(token as i64);
            st.hidden = st.prediction_hidden.take();
            st.prediction = None;
            if repeats >= max_symbols {
                pos += 1;
                repeats = 0;
            }
        }
        st.frame_offset += t_len;
        Ok(())
    }
}

/// Realtime oqim: istalgan uzunlikdagi PCM paketlar (16 kHz mono f32) qabul qiladi va har safar
/// yangi paydo bo'lgan matnni qaytaradi. RNN-T natijasi faqat oxiriga qo'shiladi (qayta yozilmaydi).
pub struct Stream {
    engine: Arc<Engine>,
    head: String,
    lang: Vec<f32>,
    chunk: usize,
    wave: Vec<f32>,
    enc: EncoderState,
    dec: DecoderState,
    published: String,
    samples: usize,
    finished: bool,
    /// Yakuniy o'tish uchun audio (faqat xotirada)
    keep: Option<Vec<f32>>,
    keep_limit: usize,
    final_text: Option<String>,
}

impl Stream {
    pub fn context_ms(&self) -> u32 {
        (self.chunk as f64 * self.engine.meta.frame_shift_ms).round() as u32
    }

    /// Hozirgacha chiqqan matn; oqim tugagach — yakuniy matn (yakuniy o'tish bo'lsa, o'shaniki).
    pub fn text(&self) -> &str {
        self.final_text.as_deref().unwrap_or(&self.published)
    }

    /// Yakuniy matn butun-fayl rejimida qayta o'qilganmi.
    pub fn final_pass(&self) -> bool {
        self.final_text.is_some()
    }

    pub fn duration(&self) -> f64 {
        self.samples as f64 / self.engine.meta.sample_rate as f64
    }

    pub fn sample_rate(&self) -> u32 {
        self.engine.meta.sample_rate
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<String> {
        if self.finished {
            return Ok(String::new());
        }
        self.samples += samples.len();
        self.wave.extend_from_slice(samples);
        if let Some(buf) = &mut self.keep {
            if buf.len() + samples.len() > self.keep_limit {
                self.keep = None; // juda uzun: yakuniy o'tish bo'lmaydi, xotira bo'shatiladi
            } else {
                buf.extend_from_slice(samples);
            }
        }
        self.advance(false)
    }

    /// Oqim oxiri: qolgan audio ishlanadi va oxirgi matn qaytadi.
    pub fn finish(&mut self) -> Result<String> {
        if self.finished {
            return Ok(String::new());
        }
        let delta = self.advance(true)?;
        self.finished = true;
        if let Some(audio) = self.keep.take()
            && !audio.is_empty()
        {
            let opts = Options { head: self.head.clone(), language: self.lang.clone() };
            self.final_text = Some(self.engine.transcribe(&audio, &opts)?.text);
        }
        Ok(delta)
    }

    fn advance(&mut self, last: bool) -> Result<String> {
        let engine = Arc::clone(&self.engine);
        let mel_frames = engine.mel.frames(self.wave.len());
        let mel = if mel_frames > 0 {
            let count = (mel_frames - 1) * engine.mel.hop() + engine.mel.n_fft();
            let mel = engine.mel.compute(&self.wave[..count]);
            self.wave.drain(..mel_frames * engine.mel.hop());
            mel
        } else {
            Vec::new()
        };
        let encoded = engine.encode(&mut self.enc, &mel, Some(self.chunk), last, &self.lang)?;
        let head = engine.head(&self.head)?;
        if encoded.frames > 0 {
            head.decode(&encoded, &mut self.dec)?;
        }
        let mut text = head.tokenizer.decode(&self.dec.tokens);
        if !last {
            // Yarim UTF-8 belgi (bayt tokenlar) keyingi paketda to'liq chiqadi
            text.truncate(text.trim_end_matches('\u{FFFD}').len());
        }
        let delta = match text.strip_prefix(self.published.as_str()) {
            Some(rest) => rest.to_string(),
            None => text.chars().skip(self.published.chars().count()).collect(),
        };
        self.published = text;
        Ok(delta)
    }
}
