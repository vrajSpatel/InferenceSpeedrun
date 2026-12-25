FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.6.8 /uv /bin/uv
WORKDIR /srv
ENV PATH="/srv/.venv/bin:$PATH" HF_HOME=/srv/hf UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./

FROM base AS models
RUN uv sync --frozen --no-dev --group export --no-cache
COPY app/__init__.py app/config.py app/backends.py app/
COPY scripts/__init__.py scripts/download_model.py scripts/export_onnx.py scripts/
RUN python -m scripts.download_model && python -m scripts.export_onnx

FROM base
RUN uv sync --frozen --no-dev --no-cache
COPY --from=models /srv/hf hf
COPY --from=models /srv/models models
COPY app app
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
