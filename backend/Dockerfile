# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install ".[observability]"

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PMM_ENV=prod \
    PMM_LOG_JSON=1 \
    PMM_HOST=0.0.0.0 \
    PMM_PORT=8000 \
    PMM_DATABASE_URL=sqlite+aiosqlite:////data/planmymeals.db \
    PMM_CHECKPOINT_PATH=/data/checkpoints.sqlite
COPY --from=build /install /usr/local
WORKDIR /app
# Schema migrations: run `alembic upgrade head` as a deploy step (k8s initContainer / compose one-shot), not at app start.
COPY alembic.ini ./
COPY migrations ./migrations
RUN useradd --create-home --uid 10001 app && mkdir /data && chown app /data
USER app
VOLUME ["/data"]
EXPOSE 8000 8001
# The MCP server reuses this image: docker run ... planmymeals planmymeals-mcp http --host 0.0.0.0 --allowed-host <public-host:port>
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"
CMD ["python", "-m", "planmymeals"]
