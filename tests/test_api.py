from concurrent.futures import ThreadPoolExecutor

import pytest

from app.config import MAX_CHARS, MAX_ITEMS


def test_health_reports_stage(client):
    assert client.get("/health").json() == {"status": "ok", "stage": "baseline"}


def test_single_text(client):
    response = client.post("/predict", json={"text": "a warm, funny and touching film"})
    assert response.status_code == 200
    [result] = response.json()["results"]
    assert result["label"] == "POSITIVE"
    assert 0.5 <= result["score"] <= 1


def test_list_keeps_order(client):
    texts = ["i loved it", "a boring mess", "simply wonderful"]
    response = client.post("/predict", json={"text": texts})
    labels = [result["label"] for result in response.json()["results"]]
    assert labels == ["POSITIVE", "NEGATIVE", "POSITIVE"]


def test_longest_allowed_input(client):
    response = client.post("/predict", json={"text": "?" * MAX_CHARS})
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "text must not be empty"),
        ("   ", "text must not be empty"),
        ([], "text list must not be empty"),
        (["fine", ""], "text must not be empty"),
        ("a" * (MAX_CHARS + 1), f"at most {MAX_CHARS} characters"),
        (["ok"] * (MAX_ITEMS + 1), f"at most {MAX_ITEMS} texts"),
    ],
)
def test_rejects_bad_input(client, text, message):
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 422
    assert message in response.json()["detail"][0]["msg"]


@pytest.mark.parametrize("body", [{}, {"text": None}, {"text": 5}, {"text": [1]}])
def test_rejects_wrong_types(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_concurrent_requests_get_their_own_answer(client):
    cases = [("an excellent movie", "POSITIVE"), ("a terrible movie", "NEGATIVE")] * 20

    def predict(case):
        response = client.post("/predict", json={"text": case[0]})
        return response.json()["results"][0]["label"]

    with ThreadPoolExecutor(8) as pool:
        labels = list(pool.map(predict, cases))
    assert labels == [expected for _, expected in cases]


def test_metrics_count_requests(client):
    def value(name):
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(name + " "):
                return float(line.split()[-1])
        return 0.0

    ok = 'predict_requests_total{stage="baseline",status="200"}'
    rejected = 'predict_requests_total{stage="baseline",status="422"}'
    texts = 'predict_texts_total{stage="baseline"}'
    latency = 'predict_latency_seconds_count{stage="baseline"}'
    before = [value(name) for name in (ok, rejected, texts, latency)]

    client.post("/predict", json={"text": ["good", "bad"]})
    client.post("/predict", json={"text": ""})

    after = [value(name) for name in (ok, rejected, texts, latency)]
    assert [b - a for a, b in zip(before, after, strict=True)] == [1, 1, 2, 2]
