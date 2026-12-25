from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from transformers import AutoTokenizer

from app.config import MAX_TOKENS, MODEL_ID, MODEL_REVISION, Stage

LABELS = ["NEGATIVE", "POSITIVE"]
WARMUP_TEXTS = ["good", "a short sentence to warm up", "a much longer sentence " * 10]


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float


class Backend(ABC):
    tensor_type = "np"

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)

    def tokenize(self, texts: list[str]):
        return self.tokenizer(
            texts,
            truncation=True,
            max_length=MAX_TOKENS,
            padding=len(texts) > 1,
            return_tensors=self.tensor_type,
        )

    @abstractmethod
    def run(self, inputs) -> np.ndarray:
        """Return one row of logits per text."""

    def predict(self, texts: list[str]) -> list[Prediction]:
        return to_predictions(self.run(self.tokenize(texts)))

    def warm_up(self, rounds: int = 5):
        for _ in range(rounds):
            for text in WARMUP_TEXTS:
                self.predict([text])
            self.predict(WARMUP_TEXTS)


class TorchBackend(Backend):
    tensor_type = "pt"

    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification

        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, dtype=torch.float32
        ).eval()

    def run(self, inputs) -> np.ndarray:
        return self.model(**inputs).logits.detach().numpy()


class TunedTorchBackend(TorchBackend):
    def __init__(self, threads: int):
        import torch

        torch.set_num_threads(threads)
        super().__init__()
        self.inference_mode = torch.inference_mode

    def run(self, inputs) -> np.ndarray:
        with self.inference_mode():
            return self.model(**inputs).logits.numpy()


class OnnxBackend(Backend):
    def __init__(self, stage: Stage, profile_prefix: str | None = None):
        import onnxruntime as ort

        super().__init__()
        if not stage.model_file.exists():
            raise FileNotFoundError(
                f"{stage.model_file} is missing, run: uv run python -m scripts.export_onnx"
            )
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = stage.threads
        if profile_prefix:
            options.enable_profiling = True
            options.profile_file_prefix = profile_prefix
        self.session = ort.InferenceSession(
            stage.model_file, options, providers=["CPUExecutionProvider"]
        )

    def run(self, inputs) -> np.ndarray:
        feed = {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64),
        }
        return self.session.run(["logits"], feed)[0]


def to_predictions(logits: np.ndarray) -> list[Prediction]:
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    scores = exp / exp.sum(axis=-1, keepdims=True)
    return [Prediction(LABELS[row.argmax()], float(row.max())) for row in scores]


def load_backend(stage: Stage) -> Backend:
    if stage.backend == "torch":
        backend = TorchBackend()
    elif stage.backend == "torch-tuned":
        backend = TunedTorchBackend(stage.threads)
    elif stage.backend == "onnx":
        backend = OnnxBackend(stage)
    else:
        raise ValueError(f"Unknown backend '{stage.backend}'")
    if stage.warmup:
        backend.warm_up()
    return backend
