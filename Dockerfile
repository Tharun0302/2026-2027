FROM node:22-bookworm-slim AS ui
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --include=dev --no-audit --no-fund
COPY frontend/ ./frontend/
RUN VITE_HOSTED_DEMO=1 npm run build

FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    DATABASE_URL=sqlite:////tmp/cardiosense.db
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --create-home cardiosense
COPY backend/runtime.in backend/requirements.txt ./backend/
RUN python -m pip install --no-cache-dir -c backend/requirements.txt -r backend/runtime.in
COPY alembic.ini ./
COPY backend/ ./backend/
COPY --from=ui /app/frontend/dist ./frontend/dist
USER cardiosense
EXPOSE 10000
CMD ["sh", "-c", "python -m alembic upgrade head && exec python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
