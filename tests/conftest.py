import pytest
from fastapi.testclient import TestClient

from app.config import get_stage
from app.main import create_app


@pytest.fixture(scope="session")
def client():
    with TestClient(create_app(get_stage("baseline"))) as client:
        yield client
