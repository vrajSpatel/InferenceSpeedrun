from dataclasses import dataclass
from typing import Protocol

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import MAX_TOKENS, MODEL_ID, MODEL_REVISION, Stage


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float


class Backend(Protocol):
    def predict(self, texts: list[str]) -> list[Prediction]: ...


class TorchBackend:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, dtype=torch.float32
        )
        self.model.eval()
        self.labels = self.model.config.id2label

    def predict(self, texts: list[str]) -> list[Prediction]:
        return [self._predict_one(text) for text in texts]

    def _predict_one(self, text: str) -> Prediction:
        inputs = self.tokenizer(text, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
        logits = self.model(**inputs).logits[0]
        score, index = logits.softmax(dim=-1).max(dim=-1)
        return Prediction(label=self.labels[index.item()], score=score.item())


def load_backend(stage: Stage) -> Backend:
    if stage.backend == "torch":
        return TorchBackend()
    raise ValueError(f"Unknown backend '{stage.backend}'")
