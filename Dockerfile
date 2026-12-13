FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 FASTEMBED_CACHE_PATH=/models CIE_DATA_DIR=/data

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY cie ./cie
COPY samples ./samples
# Bake the local embedding and reranking models into the image.
RUN python -c "from cie.config import Settings as S; from cie.models_ml import Embedder, Reranker; \
s=S(); assert Embedder(s.embedding_model).available and Reranker(s.reranker_model).available"

RUN mkdir -p /data && chmod 777 /data
VOLUME /data
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "uvicorn cie.api:app --host 0.0.0.0 --port ${PORT}"]
