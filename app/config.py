import os
from dataclasses import dataclass

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
DATASET_ID = "stanfordnlp/sst2"
DATASET_REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"

MAX_TOKENS = 512
MAX_CHARS = 2000
MAX_ITEMS = 32


@dataclass(frozen=True)
class Stage:
    name: str
    backend: str


STAGES = {
    stage.name: stage
    for stage in [
        Stage(name="baseline", backend="torch"),
    ]
}


def get_stage(name: str | None = None) -> Stage:
    name = name or os.getenv("STAGE", "baseline")
    if name not in STAGES:
        raise ValueError(f"Unknown stage '{name}', expected one of: {', '.join(STAGES)}")
    return STAGES[name]
