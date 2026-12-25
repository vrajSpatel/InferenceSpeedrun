import pytest

from app.config import get_stage
from scripts.data import load_split


def test_baseline_accuracy_on_fixed_sentences(client):
    sentences, targets = load_split("validation")
    predictions = client.app.state.backend.predict(sentences[:200])
    correct = sum(
        (p.label == "POSITIVE") == bool(target)
        for p, target in zip(predictions, targets[:200], strict=True)
    )
    assert correct >= 176


def test_stage_comes_from_env(monkeypatch):
    monkeypatch.setenv("STAGE", "baseline")
    assert get_stage().name == "baseline"


def test_unknown_stage_is_rejected():
    with pytest.raises(ValueError, match="Unknown stage 'warp-speed'"):
        get_stage("warp-speed")
