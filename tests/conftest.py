import pytest
from fastapi.testclient import TestClient

from app.backends import load_backend
from app.config import get_stage
from app.main import create_app
from scripts.data import load_split


@pytest.fixture(scope="session")
def client():
    with TestClient(create_app(get_stage("baseline"))) as client:
        yield client


@pytest.fixture(scope="session")
def fixed_sentences():
    sentences, targets = load_split("validation")
    return sentences[:200], targets[:200]


@pytest.fixture(scope="session")
def baseline_predictions(fixed_sentences):
    backend = load_backend(get_stage("baseline"))
    return [backend.predict([sentence])[0] for sentence in fixed_sentences[0]]
