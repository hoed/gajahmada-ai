# Independent Hugging Face Docker Space for GNNM OptiCore-1B (Rust Candle Engine)
# Build context: repository root (so `rust/opticore-engine` is available), e.g.:
#   docker build -f deploy/hf-space-opticore-1b/Dockerfile -t opticore-1b-space .

FROM rust:1.83-bookworm AS builder
WORKDIR /build
COPY rust/opticore-engine /build/rust/opticore-engine
RUN cargo build --release --manifest-path /build/rust/opticore-engine/Cargo.toml

FROM debian:bookworm-slim AS runtime
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    python3 \
    python3-pip \
    && pip3 install --no-cache-dir --break-system-packages "huggingface_hub>=0.24.0" \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/rust/opticore-engine/target/release/opticore-engine /usr/local/bin/opticore-engine
COPY deploy/hf-space-opticore-1b/start.sh /app/start.sh
RUN chmod +x /app/start.sh && mkdir -p /app/model

ENV PORT=7860
ENV GAJAHMADA_HF_MODEL_REPO_OPTICORE_1B="Hoedhud/GNNM_opticore_1b"
EXPOSE 7860

CMD ["/app/start.sh"]
