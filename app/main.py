import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, field_validator

from app.backends import load_backend
from app.config import MAX_CHARS, MAX_ITEMS, Stage, get_stage
from app.metrics import Metrics, MetricsMiddleware


class PredictRequest(BaseModel):
    text: str | list[str]

    @field_validator("text")
    @classmethod
    def check_text(cls, value):
        texts = [value] if isinstance(value, str) else value
        if not texts:
            raise ValueError("text list must not be empty")
        if len(texts) > MAX_ITEMS:
            raise ValueError(f"at most {MAX_ITEMS} texts are allowed per request")
        for text in texts:
            if not text.strip():
                raise ValueError("text must not be empty")
            if len(text) > MAX_CHARS:
                raise ValueError(f"text must be at most {MAX_CHARS} characters")
        return value


class PredictionOut(BaseModel):
    label: str
    score: float


class PredictResponse(BaseModel):
    results: list[PredictionOut]


def create_app(stage: Stage | None = None) -> FastAPI:
    stage = stage or get_stage()
    metrics = Metrics(stage.name)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.backend = await run_in_threadpool(load_backend, stage)
        app.state.model_lock = asyncio.Lock()
        yield

    app = FastAPI(title="Inference Speedrun", lifespan=lifespan)
    app.add_middleware(MetricsMiddleware, metrics=metrics)

    @app.post("/predict")
    async def predict(body: PredictRequest, request: Request) -> PredictResponse:
        texts = [body.text] if isinstance(body.text, str) else body.text
        state = request.app.state
        async with state.model_lock:
            predictions = await run_in_threadpool(state.backend.predict, texts)
        metrics.record_texts(len(texts))
        return PredictResponse(
            results=[PredictionOut(label=p.label, score=p.score) for p in predictions]
        )

    @app.get("/health")
    async def health():
        return {"status": "ok", "stage": stage.name}

    @app.get("/metrics")
    async def prometheus():
        return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)

    return app
