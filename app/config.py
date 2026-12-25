import os
from dataclasses import dataclass, replace
from pathlib import Path

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
DATASET_ID = "stanfordnlp/sst2"
DATASET_REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"

ONNX_MODEL = Path("models/model.onnx")
INT8_MODEL = Path("models/model.int8.onnx")

MAX_TOKENS = 512
MAX_CHARS = 2000
MAX_ITEMS = 32


@dataclass(frozen=True)
class Stage:
    name: str
    backend: str
    model_file: Path | None = None
    threads: int | None = None
    warmup: bool = True
    batch_items: int = 1
    batch_wait_ms: float = 0
    batch_workers: int = 1
    cache_size: int = 0

    @property
    def batching(self) -> bool:
        return self.batch_items > 1 or self.batch_workers > 1


BASELINE = Stage(name="baseline", backend="torch", warmup=False)
TORCH_TUNED = Stage(name="torch-tuned", backend="torch-tuned", threads=8)
ONNX = Stage(name="onnx", backend="onnx", model_file=ONNX_MODEL, threads=8)
ONNX_INT8 = replace(ONNX, name="onnx-int8", model_file=INT8_MODEL)
BATCHING = replace(ONNX_INT8, name="batching", batch_items=4, batch_wait_ms=10)
CACHE = replace(BATCHING, name="cache", cache_size=1024)
PARALLEL = replace(
    CACHE, name="parallel", threads=1, batch_items=1, batch_wait_ms=0, batch_workers=8
)

STAGES = {
    stage.name: stage
    for stage in [BASELINE, TORCH_TUNED, ONNX, ONNX_INT8, BATCHING, CACHE, PARALLEL]
}

OVERRIDES = {
    "THREADS": ("threads", int),
    "BATCH_ITEMS": ("batch_items", int),
    "BATCH_WAIT_MS": ("batch_wait_ms", float),
    "BATCH_WORKERS": ("batch_workers", int),
    "CACHE_SIZE": ("cache_size", int),
}


def get_stage(name: str | None = None) -> Stage:
    name = name or os.getenv("STAGE", "baseline")
    if name not in STAGES:
        raise ValueError(f"Unknown stage '{name}', expected one of: {', '.join(STAGES)}")
    changes = {
        field: convert(os.environ[variable])
        for variable, (field, convert) in OVERRIDES.items()
        if variable in os.environ
    }
    return replace(STAGES[name], **changes)
