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
RUN useradd --system --create-home cardiosense
COPY backend/runtime.in backend/requirements.txt ./backend/
# Linux wheels bundle FFmpeg and libsndfile without the desktop media stack.
RUN python -m pip install --no-cache-dir --only-binary=:all: --timeout 90 \
        -c backend/requirements.txt -r backend/runtime.in imageio-ffmpeg==0.8.2 \
    && ln -s "$(python -c 'import imageio_ffmpeg as ff; print(ff.get_ffmpeg_exe())')" /usr/local/bin/ffmpeg \
    && ffmpeg -version && python -c "import soundfile"
COPY alembic.ini ./
COPY backend/ ./backend/
COPY --from=ui /app/frontend/dist ./frontend/dist
USER cardiosense
EXPOSE 10000
CMD ["sh", "-c", "python -m alembic upgrade head && exec python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
