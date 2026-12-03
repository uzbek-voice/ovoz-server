# ovoz-server

O'zbek tilida **nutqni matnga** o'giruvchi server: bitta Docker image, bitta `docker run`.
Ichida hammasi bor: HTTP API, realtime (WebSocket), gRPC, Telegram bot va CLI. **Hech narsa saqlamaydi.**

[uzbek-voice](https://github.com/uzbek-voice) loyihasining bir qismi. Model —
[GigaAM-Multilingual-v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) (MIT), Rust + ONNX Runtime'da ishlaydi:
Python va PyTorch kerak emas.

| Nima | Qayerda |
|---|---|
| Fayl → matn, OpenAI bilan mos | `POST /v1/audio/transcriptions` (HTTP, 8080) |
| Realtime (mikrofon, qo'ng'iroq) | `GET /v1/realtime` (WebSocket, 8080) |
| Fayl va realtime, gRPC | `ovoz.v1.Speech` (50051), [proto](proto/ovoz/v1/speech.proto) |
| Telegram bot | `BOT_TOKEN` berilsa yoqiladi |
| Buyruq qatori | `ovoz transcribe fayl.ogg` |

Har qanday audio/video format qabul qilinadi (ogg/opus, mp3, wav, m4a, mp4, webm, flac, ...): ffmpeg image ichida.

## Ishga tushirish

Tayyor image [Docker Hub](https://hub.docker.com/r/nbkabdulaxadov/uzbek-voice) da (model ichida, internetsiz ishlaydi):

```bash
docker run -d --name ovoz -p 8080:8080 -p 50051:50051 --tmpfs /tmp nbkabdulaxadov/uzbek-voice
```

| Teg | Nima | Yuklanadi / diskda |
|---|---|---|
| `latest`, `0.1.1` | CPU va GPU (NVIDIA, CUDA 13) — `DEVICE` bilan tanlanadi | 3.6 GB / 9.7 GB |
| `cpu`, `0.1.1-cpu` | Faqat CPU | 2.1 GB / 5.8 GB |

O'zingiz yig'moqchi bo'lsangiz (model Hugging Face'dan yuklanadi va ONNX'ga o'giriladi, build uchun ~10 GB RAM kerak):

```bash
git clone https://github.com/uzbek-voice/ovoz-server && cd ovoz-server
docker build -t ovoz .
docker run -d --name ovoz -p 8080:8080 -p 50051:50051 --tmpfs /tmp ovoz
```

Sinash:

```bash
curl -F file=@ovoz.ogg localhost:8080/v1/audio/transcriptions
```

**Telegram bot ham kerak bo'lsa:** [@BotFather](https://t.me/BotFather) da token oling va qo'shing:

```bash
cp .env.example .env    # BOT_TOKEN ni yozing
docker run -d --name ovoz --env-file .env -p 8080:8080 -p 50051:50051 --tmpfs /tmp nbkabdulaxadov/uzbek-voice
```

Telegram ochilmasa, bot qayta urinib turadi (logda `Telegram'ga ulanib bo'lmadi`), HTTP va gRPC esa ishlayveradi.
Host'da Telegram ochilib, konteynerda ochilmasa, sabab odatda DNS: konteyner lokal tarmoqning DNS serveriga
yeta olmaydi. Bunda `--dns 8.8.8.8` (yoki boshqa ochiq DNS) qo'shing.

**GPU:** image bitta, qurilma sozlamada tanlanadi: `DEVICE=auto` (standart: GPU bo'lsa GPU, aks holda CPU),
`cpu`, `cuda`, `cuda:1`. GPU uchun hostda NVIDIA drayveri va
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) kerak:

```bash
docker run -d --gpus all -p 8080:8080 -p 50051:50051 --tmpfs /tmp nbkabdulaxadov/uzbek-voice
```

Faqat CPU kerak bo'lsa — `nbkabdulaxadov/uzbek-voice:cpu`; o'zingiz yig'sangiz: `docker build -t ovoz:cpu --build-arg GPU=0 .`

## Sozlamalar

Hammasi muhit o'zgaruvchilari orqali ([.env.example](.env.example)) yoki `ovoz --help`.

| O'zgaruvchi | Standart | Nima |
|---|---|---|
| `DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:N` |
| `THREADS` | yadrolar soni, ≤ 8 | CPU oqimlari |
| `LANGUAGE` | `auto` | Standart til: `auto`, `uz`, `ru`, ... (so'rovda o'zgartirsa bo'ladi) |
| `HEAD` | `e2e` | `e2e` — tinish belgilari, katta harf va raqamlar bilan; `raw` — xom matn |
| `HTTP_ADDR` / `GRPC_ADDR` | `0.0.0.0:8080` / `0.0.0.0:50051` | Bo'sh qoldirilsa — o'chiq |
| `API_KEY` | — | Berilsa, HTTP va gRPC `Authorization: Bearer <kalit>` talab qiladi |
| `BOT_TOKEN` | — | Berilsa, Telegram bot ishga tushadi |
| `BOT_MAX_SECONDS` | `300` | Bot qabul qiladigan eng uzun ovoz |
| `MAX_CONCURRENCY` | `1` | Bir vaqtda ishlanadigan fayllar (qolganlari navbatda kutadi) |
| `MAX_STREAMS` | `4` | Bir vaqtdagi realtime oqimlar (oshsa — `503` / `RESOURCE_EXHAUSTED`) |
| `MAX_SECONDS` | `3600` | Fayl uchun eng uzun audio |
| `MAX_STREAM_SECONDS` | `3600` | Realtime oqimning eng uzun davomiyligi |
| `MAX_UPLOAD_MB` | `100` | HTTP/gRPC orqali yuboriladigan fayl hajmi |
| `CONTEXT_MS` | `640` | Realtime kechikishi: `160`, `320`, `640` (kichigi tezroq, kattasi aniqroq) |
| `FINAL_PASS_SECONDS` | `600` | Realtime oxirida audio butun-fayl rejimida qayta o'qiladi (pastga qarang); `0` — o'chiq |
| `TMP_DIR` | tizimniki | Faqat pipe orqali o'qilmaydigan formatlar uchun (masalan, ba'zi m4a) |

## HTTP API

OpenAI'ning `/v1/audio/transcriptions` endpoint'i bilan mos: OpenAI kutubxonalari `base_url` ni o'zgartirish bilan ishlaydi.

```bash
curl localhost:8080/v1/audio/transcriptions \
  -F file=@ovoz.ogg \
  -F language=uz \
  -F response_format=verbose_json
```

* Maydonlar: `file` (majburiy), `language` (`auto`, `uz`, `ru`, ... yoki aralash `uz-ru`), `head` (`e2e`/`raw`),
  `response_format`: `json` (standart), `text`, `verbose_json` (bo'laklar va vaqtlar bilan), `srt`, `vtt`.
* 30 soniyadan uzun audio modelning o'z VAD'i bilan pauzalardan bo'linadi; `verbose_json`, `srt`, `vtt` da har bo'lak vaqti bor.
* Xato: `{"error": {"message": "...", "type": "..."}}` — 400 (audio o'qilmadi), 401, 413 (juda uzun), 503 (band).
* `GET /health` — holat, qurilma, model revision'i; `GET /v1/models`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="kalit-yoki-istalgan-matn")
with open("ovoz.ogg", "rb") as f:
    print(client.audio.transcriptions.create(model="gigaam-v2", file=f).text)
```

## Realtime (WebSocket)

`ws://localhost:8080/v1/realtime?language=auto&context_ms=640`

1. Server `{"type":"ready","sample_rate":16000,"encoding":"pcm_s16le","context_ms":640,...}` yuboradi.
2. Mijoz audioni **binar** xabarlarda yuboradi: 16 kHz, mono, PCM s16le (`?encoding=pcm_f32le` — float32).
   Paket uzunligi istalgancha (masalan, 20–100 ms).
3. Yangi so'zlar paydo bo'lishi bilan: `{"type":"delta","text":" yangi so'zlar"}` — qoralama matn.
4. Mijoz `{"type":"end"}` yuboradi → server `{"type":"final","text":"...","duration":12.3,"final_pass":true}` va ulanishni yopadi.

Parametrlar: `language`, `head`, `context_ms` (`160`/`320`/`640`), `encoding`, `final_pass` (`false` — o'chirish),
`api_key` (brauzerdan sarlavha yuborib bo'lmagani uchun).

**Yakuniy o'tish.** Streaming rejimida model kelajakni kamroq ko'radi va jonli nutqda ko'proq xato qiladi
(pastdagi jadvalga qarang). Shuning uchun oqim tugaganda server butun audioni fayl rejimida qayta o'qiydi:
`final` dagi matn aniqroq va `delta`lar yig'indisidan farq qilishi mumkin. Bu qo'shimcha ~0.05 × davomiylik vaqt
oladi (1 daqiqalik nutqda CPU'da ~3 s). Audio buning uchun faqat xotirada turadi; `FINAL_PASS_SECONDS` dan
uzun oqimda u saqlanmaydi va yakuniy matn — streaming'niki.

## gRPC

[proto/ovoz/v1/speech.proto](proto/ovoz/v1/speech.proto): `Recognize` (butun audio, istalgan format) va
`StreamingRecognize` (ikki tomonlama oqim: birinchi xabar `streaming_config`, keyin PCM `audio`).
Kalit — `authorization: Bearer <kalit>` metadata'si.

```bash
cargo run --release --example grpc_client -- http://localhost:50051 file ovoz.ogg
cargo run --release --example grpc_client -- http://localhost:50051 stream ovoz.ogg 640 --paced
```

## CLI

```bash
docker run --rm -v "$PWD:/data:ro" nbkabdulaxadov/uzbek-voice transcribe /data/ovoz.ogg
docker run --rm -v "$PWD:/data:ro" nbkabdulaxadov/uzbek-voice transcribe --jsonl /data/a.ogg /data/b.mp3   # {"id","text","duration","segments"}
```

## Nima saqlanmaydi

| | |
|---|---|
| Audio | Faqat xotirada ishlanadi; ffmpeg'ga pipe orqali beriladi. Pipe'da o'qilmaydigan kam formatlar (oxirida indeksli m4a/mp4) vaqtinchalik faylga yoziladi va darhol o'chiriladi — `--tmpfs /tmp` bilan diskka umuman tushmaydi |
| Matn | Faqat javobda qaytadi |
| Foydalanuvchi ma'lumotlari | Yo'q: bazaning o'zi yo'q, ID/ism/fayl nomi yozilmaydi |
| Loglar | Faqat audio uzunligi va ishlov vaqti |

## Aniqlik va tezlik

Bitta kompyuterda o'lchangan (Intel Core Ultra 7 265KF, 8 oqim, CPU). WER — `uznorm.normalize_for_wer` dan keyin.

| | Telegram ovozli xabarlari (10 ta, jonli nutq) | FLEURS uz test (100 ta, o'qilgan matn) | Tezlik (RTF, CPU) |
|---|---|---|---|
| Fayl | 15.4% | 5.8% | 0.05 (1 daqiqa ≈ 3 s) |
| Realtime 640 ms, yakuniy o'tishsiz | 28.4% | 8.1% | 0.14 |
| Realtime 320 ms, yakuniy o'tishsiz | 30.2% | — | 0.24 |
| Realtime 160 ms, yakuniy o'tishsiz | 34.0% | 8.4% | 0.43 |

* Realtime yakuniy o'tish bilan: yakuniy matn — "Fayl" qatoridagidek.
* RTF < 1 — real vaqtdan tez. CPU'da bitta oqim 640 ms rejimda protsessorning ~15% vaqtini oladi;
  oqimlar bitta model nusxasini navbat bilan ishlatadi, shuning uchun `MAX_STREAMS` ni shunga qarab tanlang.
* ONNX eksporti PyTorch modeli bilan solishtirilgan: 58 ta faylda matn harfma-harf bir xil (`e2e` va `raw`),
  realtime — modelning o'z streaming kodi bilan bir xil.
* RAM: ~4 GB (model + ishlov). Server uchun kamida 6 GB RAM tavsiya etiladi.

## Hali tekshirilmagan

* GPU (`DEVICE=cuda`): kod va image'dagi CUDA kutubxonalari tayyor, lekin GPU'da ishlab ko'rilmagan
  (sinov kompyuterining 8 GB GPU xotirasi band edi). Model fp32, GPU'da ~3.5 GB+ bo'sh xotira kerak.
* Telegram bot haqiqiy Telegram bilan sinalmagan (matnlar va qoidalar [ovoz-bot](https://github.com/uzbek-voice/ovoz-bot) bilan bir xil).
* Bir vaqtda ko'p oqim ostidagi yuklama sinovi.

## Model

GigaAM-Multilingual-v2 (ai-sage, MIT), RNN-T, ~775M parametr, 21 til, ikki "head": `e2e` va `raw`.
Model `trust_remote_code` bilan yuklanadi, shuning uchun build **aniq commit'ga** mahkamlangan
(`GIGAAM_REVISION` build argumenti, standart `c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8`).
Eksport skripti: [export/export_onnx.py](export/export_onnx.py) — modelning o'z `to_onnx(streaming=True)`
funksiyasi; bitta `stream_step` grafi ham fayl (to'liq kontekst), ham realtime uchun ishlatiladi.

Til tegi: modelning rasmiy hujjatida o'zbek tili uchun alohida teg yo'q, sinovda `auto` eng yaxshi natija berdi.

## Ishlab chiqish

```bash
cargo test
```

Docker'siz ishga tushirish: modelni eksport qiling (`python export/export_onnx.py --out models/`, PyTorch kerak),
ONNX Runtime 1.32 kutubxonasini oling va:

```bash
ORT_DYLIB_PATH=/yo'l/libonnxruntime.so OVOZ_MODEL_DIR=models cargo run --release -- serve
```

## Litsenziya

MIT. Model — MIT ([ai-sage/GigaAM-Multilingual-v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2)).

---

## English

`ovoz-server` is a single-image Uzbek speech-to-text server: an OpenAI-compatible HTTP API
(`/v1/audio/transcriptions`), realtime over WebSocket (`/v1/realtime`, PCM in, incremental text out),
gRPC (`ovoz.v1.Speech`, unary and bidirectional streaming), a Telegram bot and a CLI. It runs
GigaAM-Multilingual-v2 (MIT) with ONNX Runtime from Rust, on CPU or GPU (`DEVICE=auto|cpu|cuda`).
Nothing is stored: audio is processed in memory and logs contain only durations. MIT licensed.
