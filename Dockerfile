# VeriFace-Shield demo image (Hugging Face Spaces compatible: port 7860, non-root user).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    VERIFACE_FRAME_ANCESTORS="https://huggingface.co https://*.huggingface.co"

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgles2 libegl1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 appuser
WORKDIR /home/appuser/app

COPY --chown=appuser:appuser requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=appuser:appuser . .
USER appuser

# Fetch license-vetted weights and fail the build if any SHA-256 digest mismatches.
RUN python -m models.download_weights \
    && python -m veriface.cli check-env --verify-weights

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request,os;urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','7860')+'/healthz',timeout=4)"

# Single worker on purpose: sessions and ring buffers live in process memory.
CMD ["sh", "-c", "uvicorn app.server:app --host 0.0.0.0 --port ${PORT}"]
