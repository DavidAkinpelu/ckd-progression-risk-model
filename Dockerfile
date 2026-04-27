FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    CKD_MODEL_DIR=/app/artifacts/model

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir ".[serve]"

EXPOSE 8000

CMD ["ckd-serve"]
