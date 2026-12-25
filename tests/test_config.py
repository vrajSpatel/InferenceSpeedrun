import pytest

from app.config import get_stage


def test_stage_comes_from_env(monkeypatch):
    monkeypatch.setenv("STAGE", "onnx")
    assert get_stage().name == "onnx"


def test_unknown_stage_is_rejected():
    with pytest.raises(ValueError, match="Unknown stage 'warp-speed'"):
        get_stage("warp-speed")


def test_settings_can_be_overridden(monkeypatch):
    monkeypatch.setenv("THREADS", "2")
    monkeypatch.setenv("BATCH_WAIT_MS", "2.5")
    stage = get_stage("batching")
    assert (stage.threads, stage.batch_wait_ms) == (2, 2.5)
