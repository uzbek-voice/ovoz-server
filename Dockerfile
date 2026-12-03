# syntax=docker/dockerfile:1.7
#
# Bitta image: HTTP API, WebSocket realtime, gRPC, Telegram bot va CLI.
#
#   docker build -t ovoz .                    # CPU + GPU (DEVICE sozlamasi bilan tanlanadi)
#   docker build -t ovoz:cpu --build-arg GPU=0 .   # faqat CPU, ~3 GB kichikroq
#   docker run -d -p 8080:8080 -p 50051:50051 --tmpfs /tmp ovoz
#
# Build uchun ~10 GB RAM kerak (modelni ONNX'ga eksport qilish bosqichi).

ARG GPU=1
ARG ORT_VERSION=1.32.0
ARG GIGAAM_REVISION=c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8

# 1) Model: PyTorch -> ONNX. Faqat build vaqtida; yakuniy image'da Python va PyTorch yo'q.
FROM python:3.12-slim AS export
ARG GIGAAM_REVISION
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HOME=/hf
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch==2.15.0" "torchaudio==2.11.1" "transformers==4.57.6" "onnx==1.23.2" \
        huggingface_hub safetensors sentencepiece omegaconf soundfile numpy tqdm
COPY export/export_onnx.py /export_onnx.py
RUN python /export_onnx.py --out /models --revision "${GIGAAM_REVISION}" && rm -rf /hf

# 2) ONNX Runtime kutubxonasi (va GPU=1 bo'lsa CUDA 13 + cuDNN 9) — PyPI paketlaridan
FROM python:3.12-slim AS ort
ARG GPU
ARG ORT_VERSION
# CUDA paketlari katta (~1.5 GB): sekin yoki uzilib turadigan tarmoqda ham yiqilmasin
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RUN set -eux; \
    if [ "$GPU" = "1" ]; then \
        pip install --target /pkgs "onnxruntime-gpu[cuda,cudnn]==${ORT_VERSION}"; \
    else \
        pip install --target /pkgs "onnxruntime==${ORT_VERSION}"; \
    fi; \
    mkdir -p /opt/ort/lib; \
    cp -a /pkgs/onnxruntime/capi/libonnxruntime*.so* /opt/ort/lib/; \
    ln -s "$(basename /opt/ort/lib/libonnxruntime.so.*)" /opt/ort/lib/libonnxruntime.so; \
    if [ -d /pkgs/nvidia ]; then find /pkgs/nvidia -name '*.so*' -exec cp -a {} /opt/ort/lib/ \; ; fi; \
    if [ "$GPU" = "1" ]; then \
        rm -f /opt/ort/lib/libonnxruntime_providers_tensorrt.so; \
        missing="$(LD_LIBRARY_PATH=/opt/ort/lib ldd /opt/ort/lib/libonnxruntime_providers_cuda.so | grep 'not found' | grep -v libcuda.so || true)"; \
        if [ -n "$missing" ]; then echo "CUDA provider uchun yetishmaydi: $missing"; exit 1; fi; \
    fi; \
    ls /opt/ort/lib

# 3) Rust server
FROM rust:1.99-slim AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs ./
COPY proto proto
COPY src src
RUN cargo build --release --locked && strip target/release/ovoz

# 4) Yakuniy image
FROM debian:trixie-slim
ARG GPU
ARG VERSION=0.1.1
ARG GIGAAM_REVISION
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --home-dir /nonexistent --shell /usr/sbin/nologin ovoz
COPY --from=ort /opt/ort/lib /opt/ort/lib
COPY --from=export /models /models
COPY --from=build /src/target/release/ovoz /usr/local/bin/ovoz
ENV ORT_DYLIB_PATH=/opt/ort/lib/libonnxruntime.so \
    LD_LIBRARY_PATH=/opt/ort/lib \
    OVOZ_MODEL_DIR=/models \
    DEVICE=auto \
    HTTP_ADDR=0.0.0.0:8080 \
    GRPC_ADDR=0.0.0.0:50051
LABEL org.opencontainers.image.title="ovoz-server" \
      org.opencontainers.image.description="O'zbek tilida nutqni matnga o'girish: HTTP API (OpenAI bilan mos), WebSocket realtime, gRPC, Telegram bot. GigaAM-Multilingual-v2, ONNX Runtime, CPU/GPU." \
      org.opencontainers.image.source="https://github.com/uzbek-voice/ovoz-server" \
      org.opencontainers.image.url="https://github.com/uzbek-voice/ovoz-server" \
      org.opencontainers.image.documentation="https://github.com/uzbek-voice/ovoz-server#readme" \
      org.opencontainers.image.vendor="uzbek-voice" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${VERSION}" \
      uz.uzbek-voice.model="ai-sage/GigaAM-Multilingual-v2@${GIGAAM_REVISION}" \
      uz.uzbek-voice.gpu="${GPU}"
USER ovoz
EXPOSE 8080 50051
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD ["ovoz", "health"]
ENTRYPOINT ["ovoz"]
