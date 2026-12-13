FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 FASTEMBED_CACHE_PATH=/models CIE_DATA_DIR=/data

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY cie ./cie
# Bake the local embedding and reranking models into the image.
RUN python -c "from cie.config import Settings as S; from cie.models_ml import Embedder, Reranker; \
s=S(); assert Embedder(s.embedding_model).available and Reranker(s.reranker_model).available"

VOLUME /data
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "cie.api:app", "--host", "0.0.0.0", "--port", "8000"]
