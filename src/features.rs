//! Log-mel xususiyatlari: torchaudio `MelSpectrogram(center=False, mel_scale="htk", norm=None)` va
//! `log(clamp(x, 1e-9, 1e9))` bilan bir xil hisob (modelning `FeatureExtractor`i).

use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};

pub struct Mel {
    n_fft: usize,
    hop: usize,
    n_mels: usize,
    n_freqs: usize,
    window: Vec<f32>,
    /// `[n_mels][n_freqs]`
    filters: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
}

fn hz_to_mel(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).log10()
}

fn mel_to_hz(m: f64) -> f64 {
    700.0 * (10f64.powf(m / 2595.0) - 1.0)
}

fn linspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![start];
    }
    let step = (end - start) / (n - 1) as f64;
    (0..n).map(|i| start + step * i as f64).collect()
}

impl Mel {
    pub fn new(sample_rate: u32, n_fft: usize, hop: usize, n_mels: usize) -> Self {
        let n_freqs = n_fft / 2 + 1;
        // torch.hann_window(periodic=True)
        let window = (0..n_fft)
            .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / n_fft as f64).cos()) as f32)
            .collect();
        // torchaudio.functional.melscale_fbanks(f_min=0, f_max=sr/2, norm=None, mel_scale="htk")
        let all_freqs = linspace(0.0, (sample_rate / 2) as f64, n_freqs);
        let m_pts = linspace(hz_to_mel(0.0), hz_to_mel(sample_rate as f64 / 2.0), n_mels + 2);
        let f_pts: Vec<f64> = m_pts.iter().map(|&m| mel_to_hz(m)).collect();
        let mut filters = vec![0f32; n_mels * n_freqs];
        for m in 0..n_mels {
            let (lo, mid, hi) = (f_pts[m], f_pts[m + 1], f_pts[m + 2]);
            for (f, &freq) in all_freqs.iter().enumerate() {
                let down = (freq - lo) / (mid - lo);
                let up = (hi - freq) / (hi - mid);
                filters[m * n_freqs + f] = down.min(up).max(0.0) as f32;
            }
        }
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(n_fft);
        Self { n_fft, hop, n_mels, n_freqs, window, filters, fft }
    }

    pub fn n_fft(&self) -> usize {
        self.n_fft
    }

    pub fn hop(&self) -> usize {
        self.hop
    }

    /// `center=False`: to'liq oynalar soni.
    pub fn frames(&self, samples: usize) -> usize {
        if samples < self.n_fft { 0 } else { (samples - self.n_fft) / self.hop + 1 }
    }

    /// Freym bo'yicha joylangan natija: `[frames][n_mels]`.
    pub fn compute(&self, wav: &[f32]) -> Vec<f32> {
        let frames = self.frames(wav.len());
        let mut out = vec![0f32; frames * self.n_mels];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = vec![0f32; self.n_freqs];
        for t in 0..frames {
            let start = t * self.hop;
            for (i, x) in input.iter_mut().enumerate() {
                *x = wav[start + i] * self.window[i];
            }
            self.fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .expect("FFT o'lchamlari mos");
            for (p, c) in power.iter_mut().zip(&spectrum) {
                *p = c.re * c.re + c.im * c.im;
            }
            let row = &mut out[t * self.n_mels..(t + 1) * self.n_mels];
            for (m, value) in row.iter_mut().enumerate() {
                let fb = &self.filters[m * self.n_freqs..(m + 1) * self.n_freqs];
                let energy: f32 = fb.iter().zip(&power).map(|(a, b)| a * b).sum();
                *value = energy.clamp(1e-9, 1e9).ln();
            }
        }
        out
    }
}

/// `[frames][n_mels]` -> `[n_mels][width]` (o'ng tomoni nol bilan to'ldiriladi): ONNX `[B, n_mels, T]`.
pub fn to_channels_first(frames_major: &[f32], n_mels: usize, width: usize) -> Vec<f32> {
    let frames = frames_major.len() / n_mels;
    let mut out = vec![0f32; n_mels * width];
    for t in 0..frames.min(width) {
        for m in 0..n_mels {
            out[m * width + t] = frames_major[t * n_mels + m];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_count_matches_center_false() {
        let mel = Mel::new(16000, 320, 160, 64);
        assert_eq!(mel.frames(319), 0);
        assert_eq!(mel.frames(320), 1);
        assert_eq!(mel.frames(16000), 99);
    }

    #[test]
    fn silence_is_clamped() {
        let mel = Mel::new(16000, 320, 160, 64);
        let out = mel.compute(&vec![0.0; 1600]);
        assert!(out.iter().all(|&v| (v - 1e-9f32.ln()).abs() < 1e-4));
    }

    #[test]
    fn tone_peaks_near_its_frequency() {
        let mel = Mel::new(16000, 320, 160, 64);
        let wav: Vec<f32> = (0..16000).map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 16000.0).sin()).collect();
        let out = mel.compute(&wav);
        let row = &out[10 * 64..11 * 64];
        let peak = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        // 1 kHz htk shkalasida 64 tadan taxminan 19-20-filtr
        assert!((17..=22).contains(&peak), "peak {peak}");
    }
}
