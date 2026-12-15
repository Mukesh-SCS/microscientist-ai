# MicroScientist AI Studio — code + frozen results only (no raw sponsor datasets).
# Serves connected React production build via FastAPI. GitHub Pages remains separate.
FROM node:22-bookworm AS web
WORKDIR /web
COPY studio/web/package.json studio/web/package-lock.json ./
RUN npm ci
COPY studio/web/ ./
# Connected build (DEMO_MODE=false) — same-origin /api when served by FastAPI
RUN npm run build

FROM python:3.12-slim AS api
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 \
  && rm -rf /var/lib/apt/lists/*
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt
COPY microscientist_core ./microscientist_core
COPY microscientist.py test_baseline.py ./
COPY splits ./splits
COPY experiments ./experiments
COPY results ./results
COPY docs ./docs
COPY reference ./reference
COPY configs ./configs
COPY RESULTS.md README.md LICENSE CITATION.cff ./
COPY studio/api ./studio/api
COPY scripts/docker_entrypoint.sh ./scripts/docker_entrypoint.sh
RUN chmod +x ./scripts/docker_entrypoint.sh
COPY --from=web /web/dist ./studio/web/dist
ENV PYTHONPATH=/app
ENV MICROSCIENTIST_SERVE_STATIC=1
ENV MICROSCIENTIST_AI_OFFLINE=1
ENV MICROSCIENTIST_PUBLIC_CLAUDE=0
# Render injects PORT; default 8000 for local docker compose
ENV PORT=8000
EXPOSE 8000
CMD ["./scripts/docker_entrypoint.sh"]
