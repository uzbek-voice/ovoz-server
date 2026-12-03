//! SentencePiece `.model` faylidan faqat dekodlash (token -> matn). C++ kutubxonasiz: protobuf'dan
//! bo'laklar ro'yxati o'qiladi va `SentencePieceProcessor::Decode` qoidalari takrorlanadi.

use std::path::Path;

use anyhow::{Context as _, Result};
use prost::Message;

#[derive(Clone, PartialEq, Message)]
struct ModelProto {
    #[prost(message, repeated, tag = "1")]
    pieces: Vec<Piece>,
    #[prost(message, optional, tag = "3")]
    normalizer_spec: Option<NormalizerSpec>,
}

#[derive(Clone, PartialEq, Message)]
struct Piece {
    #[prost(string, optional, tag = "1")]
    piece: Option<String>,
    #[prost(float, optional, tag = "2")]
    score: Option<f32>,
    #[prost(int32, optional, tag = "3")]
    kind: Option<i32>,
}

#[derive(Clone, PartialEq, Message)]
struct NormalizerSpec {
    #[prost(bool, optional, tag = "3")]
    add_dummy_prefix: Option<bool>,
    #[prost(bool, optional, tag = "4")]
    remove_extra_whitespaces: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Normal,
    Unknown,
    Control,
    Byte,
}

const SPACE: char = '\u{2581}';
const UNK_SURFACE: &str = " \u{2047} ";

pub struct Tokenizer {
    pieces: Vec<(String, Kind)>,
    strip_bos_space: bool,
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("{} o'qilmadi", path.display()))?;
        Self::from_bytes(&bytes).with_context(|| format!("{} SentencePiece modeli emas", path.display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let model = ModelProto::decode(bytes)?;
        let spec = model.normalizer_spec.unwrap_or_default();
        let strip_bos_space =
            spec.add_dummy_prefix.unwrap_or(true) || spec.remove_extra_whitespaces.unwrap_or(true);
        let pieces = model
            .pieces
            .into_iter()
            .map(|p| {
                let kind = match p.kind.unwrap_or(1) {
                    2 => Kind::Unknown,
                    3 => Kind::Control,
                    6 => Kind::Byte,
                    _ => Kind::Normal, // NORMAL, USER_DEFINED, UNUSED
                };
                (p.piece.unwrap_or_default(), kind)
            })
            .collect();
        Ok(Self { pieces, strip_bos_space })
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut text = String::new();
        let mut bytes: Vec<u8> = Vec::new();
        let mut bos = true;
        for &id in ids {
            let Some((piece, kind)) = self.pieces.get(id as usize) else { continue };
            if *kind == Kind::Byte {
                if let Some(b) = parse_byte(piece) {
                    bytes.push(b);
                }
                continue;
            }
            flush_bytes(&mut bytes, &mut text, &mut bos);
            let surface = match kind {
                Kind::Control => String::new(),
                Kind::Unknown => UNK_SURFACE.to_string(),
                _ => {
                    let mut p = piece.as_str();
                    if bos && self.strip_bos_space {
                        p = p.strip_prefix(SPACE).unwrap_or(p);
                    }
                    p.replace(SPACE, " ")
                }
            };
            if *kind != Kind::Control {
                bos = false;
            }
            text.push_str(&surface);
        }
        flush_bytes(&mut bytes, &mut text, &mut bos);
        text
    }
}

fn parse_byte(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}

fn flush_bytes(bytes: &mut Vec<u8>, text: &mut String, bos: &mut bool) {
    if bytes.is_empty() {
        return;
    }
    text.push_str(&String::from_utf8_lossy(bytes));
    bytes.clear();
    *bos = false;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(pieces: &[(&str, i32)]) -> Tokenizer {
        let model = ModelProto {
            pieces: pieces
                .iter()
                .map(|(p, k)| Piece { piece: Some(p.to_string()), score: Some(0.0), kind: Some(*k) })
                .collect(),
            normalizer_spec: None,
        };
        Tokenizer::from_bytes(&model.encode_to_vec()).unwrap()
    }

    #[test]
    fn joins_pieces_and_strips_first_space() {
        let t = tok(&[("<unk>", 2), ("▁salom", 1), ("▁dun", 1), ("yo", 1), ("<s>", 3), ("<0xC3>", 6), ("<0xA9>", 6)]);
        assert_eq!(t.decode(&[1, 2, 3]), "salom dunyo");
        assert_eq!(t.decode(&[4, 1]), "salom");
        assert_eq!(t.decode(&[2, 5, 6]), "dun\u{e9}");
        assert_eq!(t.decode(&[0]), " \u{2047} ");
        assert_eq!(t.decode(&[5]), "\u{fffd}");
    }
}
