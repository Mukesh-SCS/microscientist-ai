# MicroScientist AI Studio — code + frozen results only (no raw datasets).
FROM node:22-bookworm AS web
WORKDIR /web
COPY studio/web/package.json studio/web/package-lock.json ./
RUN npm ci
COPY studio/web/ ./
RUN npm run build

FROM python:3.12-slim AS api
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY microscientist_core ./microscientist_core
COPY microscientist.py test_baseline.py ./
COPY splits ./splits
COPY experiments ./experiments
COPY results ./results
COPY docs ./docs
COPY RESULTS.md README.md LICENSE CITATION.cff ./
COPY studio/api ./studio/api
COPY --from=web /web/dist ./studio/web/dist
ENV PYTHONPATH=/app
ENV MICROSCIENTIST_SERVE_STATIC=1
EXPOSE 8000
CMD ["uvicorn", "studio.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
