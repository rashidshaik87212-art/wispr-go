FROM python:3.12-slim-bookworm

COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libespeak-ng1 \
    libgomp1 \
    libsndfile1 \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN python -m venv /app/.venv \
  && /app/.venv/bin/pip install --no-cache-dir -r requirements.txt

ARG INSTALL_KOKORO_MODELS=true
RUN mkdir -p /app/models && if [ "$INSTALL_KOKORO_MODELS" = "true" ]; then \
    curl -fsSL -o /app/models/kokoro-v1.0.int8.onnx \
      https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx && \
    curl -fsSL -o /app/models/voices-v1.0.bin \
      https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin; \
  fi

COPY index.html server.js tts_worker.py ./

ENV PORT=8080 \
    NODE_ENV=production \
    PYTHONUNBUFFERED=1

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:' + (process.env.PORT || 8080) + '/api/health').then((r) => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

CMD ["node", "server.js"]
