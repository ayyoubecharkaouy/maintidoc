FROM node:24-bookworm-slim AS ocr
WORKDIR /build
COPY package.json package-lock.json ./
RUN npm ci --omit=dev --no-audit --no-fund

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends poppler-utils libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ocr /usr/local/bin/node /usr/local/bin/node
WORKDIR /app/backend
COPY --from=ocr /build/node_modules ./node_modules
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY *.py ocr.mjs ./
USER 1000:1000
CMD ["python", "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8001", "--no-access-log"]
