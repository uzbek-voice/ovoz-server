//! Uzun audioni VAD ehtimolliklari bo'yicha 30 s dan oshmaydigan bo'laklarga ajratish.
//! Modelning `speech_timestamps`, `_min_prob_cuts` va `_segment_audio_file` funksiyalari bilan bir xil.

#[derive(Debug, Clone, Copy)]
pub struct SegmentOptions {
    pub threshold: f64,
    pub neg_threshold: f64,
    pub min_speech: f64,
    pub min_silence: f64,
    pub merge_gap: f64,
    pub pad: f64,
    pub limit: f64,
}

impl Default for SegmentOptions {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            neg_threshold: 0.35,
            min_speech: 0.1,
            min_silence: 0.1,
            merge_gap: 0.7,
            pad: 0.2,
            limit: 30.0,
        }
    }
}

/// Nutq oraliqlari (soniya), gisterezis bilan.
pub fn speech_timestamps(probs: &[f32], step_sec: f64, duration: f64, o: &SegmentOptions) -> Vec<(f64, f64)> {
    let min_silence_steps = (o.min_silence / step_sec - 1e-9).ceil() as i64;
    let per_sec = 1.0 / step_sec;
    let mut speeches = Vec::new();
    let (mut triggered, mut start, mut temp_end) = (false, 0i64, None::<i64>);
    for (step, &p) in probs.iter().enumerate() {
        let (step, p) = (step as i64, p as f64);
        if p >= o.threshold {
            temp_end = None;
            if !triggered {
                triggered = true;
                start = step;
            }
            continue;
        }
        if p < o.neg_threshold && triggered {
            let end = *temp_end.get_or_insert(step);
            if step - end + 1 < min_silence_steps {
                continue;
            }
            if (end - start) as f64 * step_sec > o.min_speech {
                speeches.push((start as f64 / per_sec, end as f64 / per_sec));
            }
            temp_end = None;
            triggered = false;
        }
    }
    if triggered && duration - start as f64 / per_sec > o.min_speech {
        speeches.push((start as f64 / per_sec, duration));
    }
    speeches
}

/// Uzun nutqni eng past ehtimollikdagi joylardan kesish nuqtalari.
fn min_prob_cuts(start: f64, end: f64, probs: &[f32], per_sec: f64, limit: f64, margin: f64) -> Vec<f64> {
    if end - start <= limit {
        return Vec::new();
    }
    let parts = ((end - start) / limit).ceil();
    let lo = ((start + margin) * per_sec - 1e-9).ceil() as i64;
    let hi = ((end - margin) * per_sec - 1e-9).ceil() as i64;
    let mut best: Option<(f32, i64)> = None;
    for k in lo.max(0)..hi {
        let t = k as f64 / per_sec;
        if ((t - start) / limit).ceil() + ((end - t) / limit).ceil() != parts {
            continue;
        }
        let p = probs.get(k as usize).copied().unwrap_or(f32::INFINITY);
        if best.is_none_or(|(bp, _)| p < bp) {
            best = Some((p, k));
        }
    }
    let Some((_, k)) = best else {
        return (1..parts as i64).map(|q| start + (end - start) * q as f64 / parts).collect();
    };
    let cut = k as f64 / per_sec;
    let mut out = min_prob_cuts(start, cut, probs, per_sec, limit, margin);
    out.push(cut);
    out.extend(min_prob_cuts(cut, end, probs, per_sec, limit, margin));
    out
}

/// Bo'lak chegaralari (soniya): har biri `limit` dan oshmaydi.
pub fn boundaries(probs: &[f32], step_sec: f64, duration: f64, o: &SegmentOptions) -> Vec<(f64, f64)> {
    let speech = speech_timestamps(probs, step_sec, duration, o);
    let inner = o.limit - (2.0 * o.pad).max(o.merge_gap) - 0.001;
    let margin = 0.1 * o.limit;
    let mut segs: Vec<(f64, f64)> = Vec::new();
    for (start, end) in speech {
        let mut edges = vec![start];
        edges.extend(min_prob_cuts(start, end, probs, 1.0 / step_sec, inner, margin));
        edges.push(end);
        segs.extend(edges.windows(2).map(|w| (w[0], w[1])));
    }
    let mut groups: Vec<(usize, usize)> = Vec::new();
    for q in 0..segs.len() {
        match groups.last_mut() {
            Some(g) if segs[q].0 - segs[q - 1].1 <= o.merge_gap + 1e-9 => g.1 = q,
            _ => groups.push((q, q)),
        }
    }
    let mut out = Vec::new();
    for (i, j) in groups {
        let (mut start, end) = ((segs[i].0 - o.pad).max(0.0), (segs[j].1 + o.pad).min(duration));
        let mut k = i;
        while end - start > o.limit + 1e-9 {
            // (pauza uzunligi, o'rtasi, indeks) bo'yicha eng kattasi — Python'dagi max(cands)
            let mut best: Option<(f64, f64, usize)> = None;
            for m in k..j {
                let mid = (segs[m].1 + segs[m + 1].0) / 2.0;
                if mid - start > o.limit + 1e-9 {
                    break;
                }
                let cand = (segs[m + 1].0 - segs[m].1, mid, m);
                if best.is_none_or(|b| cand.partial_cmp(&b).is_some_and(|c| c.is_gt())) {
                    best = Some(cand);
                }
            }
            let Some((_, mid, m)) = best else { break };
            out.push((start, mid));
            start = mid;
            k = m + 1;
        }
        out.push((start, end));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probs(spec: &[(usize, f32)]) -> Vec<f32> {
        spec.iter().flat_map(|&(n, p)| std::iter::repeat_n(p, n)).collect()
    }

    #[test]
    fn finds_speech_with_hysteresis() {
        let o = SegmentOptions::default();
        // 0.04 s qadam: 1 s jim, 2 s nutq, 1 s jim
        let p = probs(&[(25, 0.1), (50, 0.9), (25, 0.1)]);
        let s = speech_timestamps(&p, 0.04, 4.0, &o);
        assert_eq!(s.len(), 1);
        assert!((s[0].0 - 1.0).abs() < 1e-9 && (s[0].1 - 3.0).abs() < 1e-9);
    }

    #[test]
    fn merges_close_segments_and_pads() {
        let o = SegmentOptions::default();
        let p = probs(&[(25, 0.1), (25, 0.9), (10, 0.1), (25, 0.9), (25, 0.1)]);
        let b = boundaries(&p, 0.04, 4.4, &o);
        assert_eq!(b.len(), 1);
        assert!((b[0].0 - 0.8).abs() < 1e-9 && (b[0].1 - 3.6).abs() < 1e-9);
    }

    #[test]
    fn long_speech_is_split_under_limit() {
        let o = SegmentOptions::default();
        let mut p = probs(&[(2000, 0.9)]); // 80 s uzluksiz nutq
        p[900] = 0.6; // eng past nuqta
        let b = boundaries(&p, 0.04, 80.0, &o);
        assert!(b.len() >= 3);
        assert!(b.iter().all(|(s, e)| e - s <= 30.0 + 1e-6), "{b:?}");
        assert!((b[0].0).abs() < 1e-9 && (b.last().unwrap().1 - 80.0).abs() < 1e-9);
    }
}
