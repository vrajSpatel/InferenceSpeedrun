import pytest
from fastapi.testclient import TestClient

from app.config import STAGES, get_stage
from app.main import create_app

FLOAT_STAGES = ["torch-tuned", "onnx"]
INT8_STAGES = ["onnx-int8", "batching", "cache", "parallel"]
MAX_INT8_DISAGREEMENT = 0.03


def predict_all(stage, sentences):
    results = []
    with TestClient(create_app(get_stage(stage))) as client:
        for start in range(0, len(sentences), 20):
            response = client.post("/predict", json={"text": sentences[start : start + 20]})
            assert response.status_code == 200
            results += response.json()["results"]
    return results


def test_every_stage_is_covered():
    assert {"baseline", *FLOAT_STAGES, *INT8_STAGES} == set(STAGES)


def test_baseline_is_accurate(fixed_sentences, baseline_predictions):
    correct = sum(
        (p.label == "POSITIVE") == bool(target)
        for p, target in zip(baseline_predictions, fixed_sentences[1], strict=True)
    )
    assert correct >= 176


@pytest.mark.parametrize("stage", FLOAT_STAGES)
def test_float_stages_match_baseline(stage, fixed_sentences, baseline_predictions):
    results = predict_all(stage, fixed_sentences[0])
    assert [r["label"] for r in results] == [p.label for p in baseline_predictions]
    assert [r["score"] for r in results] == pytest.approx(
        [p.score for p in baseline_predictions], abs=1e-3
    )


@pytest.mark.parametrize("stage", INT8_STAGES)
def test_int8_stages_rarely_disagree(stage, fixed_sentences, baseline_predictions):
    results = predict_all(stage, fixed_sentences[0])
    flipped = sum(r["label"] != p.label for r, p in zip(results, baseline_predictions, strict=True))
    print(f"{stage}: {flipped} of {len(results)} labels differ")
    assert flipped / len(results) <= MAX_INT8_DISAGREEMENT
