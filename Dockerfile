FROM python:3.12-slim

ARG INSTALL_PLAYWRIGHT=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    ENABLE_PLAYWRIGHT=${INSTALL_PLAYWRIGHT}

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    if [ "${INSTALL_PLAYWRIGHT}" = "1" ]; then \
        pip install --no-cache-dir "playwright>=1.48.0,<2.0.0" && \
        playwright install --with-deps chromium; \
    fi

COPY app.py .

RUN chmod -R a+rX /app

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"7860\")}/health', timeout=4)"

CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860} --workers ${WEB_CONCURRENCY:-1}"]
