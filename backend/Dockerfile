# Multi-stage container for Wisp (Console + Widget + FastAPI backend)
FROM node:22-alpine AS frontend-builder
WORKDIR /build

COPY console/package*.json /build/console/
RUN cd /build/console && npm ci --no-audit --no-fund
COPY console /build/console
RUN cd /build/console && npm run build

COPY widget/package*.json /build/widget/
RUN cd /build/widget && npm ci --no-audit --no-fund
COPY widget /build/widget
RUN cd /build/widget && npm run build

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Keep container user 'aabe' intact for compatibility with existing local/CI volumes
RUN useradd --create-home --shell /bin/bash aabe
WORKDIR /app

COPY backend/pyproject.toml /app/backend/pyproject.toml
COPY backend/app /app/backend/app
COPY backend/alembic /app/backend/alembic
COPY backend/alembic.ini /app/backend/alembic.ini
COPY presets /app/presets
COPY --from=frontend-builder /build/widget/dist /app/widget/dist
COPY --from=frontend-builder /build/console/dist /app/console/dist

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir /app/backend && \
    chown -R aabe:aabe /app

USER aabe
WORKDIR /app/backend
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
