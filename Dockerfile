FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/data/models/hf PADDLE_PDX_CACHE_HOME=/data/models/paddlex \
    RECEIPT_OCR_CACHE=/data/ocr RECEIPT_OCR_BACKEND=viesvtr RECEIPT_DATABASE=/data/receipts.sqlite

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN pip install --no-cache-dir uv==0.13.6 \
    && uv sync --frozen --no-dev --extra ocr --extra vlm --extra serve --extra viesvtr \
    && useradd --uid 10001 --create-home app \
    && mkdir -p /data && chown app:app /data
USER app
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "receipt_ie.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]