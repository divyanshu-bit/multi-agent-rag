FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir --upgrade pip uv

COPY requirements.txt ./
RUN uv pip install --system -r requirements.txt

COPY src ./src
COPY .env.example .env

# Qdrant is expected at localhost:6333 (docker compose service `qdrant`)
EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
