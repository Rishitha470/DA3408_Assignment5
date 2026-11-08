"""test_eta_app.py -- pytest suite for eta_app (Part A2).   Run: pytest -q test_eta_app.py"""
import re
import uuid

import pytest
from fastapi.testclient import TestClient

import eta_app

client = TestClient(eta_app.app)
URL = "/v1/models/eta:predict"


def row(**kw):
    r = dict(distance_km=12.0, n_stops=3, hour=10, weekday=2,
             traffic_index=0.4, rain=0, weight_kg=5.0)
    r.update(kw)
    return r


def post(instances, headers=None):
    return client.post(URL, json={"instances": instances}, headers=headers or {})


# happy path
def test_valid_single_request():
    r = post([row()])
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 1
    assert isinstance(body["predictions"][0], float)
    assert body["model_version"] == eta_app.MODEL_VERSION
    assert body["request_id"] == r.headers["X-Request-ID"]


def test_predictions_rounded_to_one_decimal():
    p = post([row(), row(distance_km=33.3)]).json()["predictions"]
    assert all(round(x, 1) == x for x in p)


def test_batch_order_preserved():
    rows = [row(distance_km=d) for d in (5, 80, 20, 140, 1)]
    batch = post(rows).json()["predictions"]
    singles = [post([r]).json()["predictions"][0] for r in rows]
    assert batch == singles


# invalid input
@pytest.mark.parametrize("bad, field", [
    (row(distance_km=600), "distance_km"),      # out of range
    (row(hour=24), "hour"),                     # out of range
    (row(rain=2), "rain"),                      # not 0/1
    (row(weight_kg=0), "weight_kg"),            # must be > 0
    (row(n_stops="many"), "n_stops"),           # wrong type
])
def test_invalid_field_returns_422(bad, field):
    r = post([bad])
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_failed"
    assert any(field in d["field"] for d in body["details"])


def test_missing_field_returns_422():
    bad = row()
    del bad["traffic_index"]
    r = post([bad])
    assert r.status_code == 422
    assert any("traffic_index" in d["field"] for d in r.json()["details"])


def test_cross_field_infeasible():
    r = post([row(distance_km=151, n_stops=21)])
    assert r.status_code == 422
    assert "infeasible" in str(r.json()["details"]).lower()


def test_cross_field_boundary_is_allowed():
    # exactly 150 km / 20 stops is NOT > 150 and > 20, so it is feasible
    assert post([row(distance_km=150, n_stops=20)]).status_code == 200


def test_empty_batch_rejected():
    assert post([]).status_code == 422


def test_batch_size_limits():
    assert post([row()] * 500).status_code == 200
    assert post([row()] * 501).status_code == 422


# request id
def test_request_id_echoed():
    r = post([row()], headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"
    assert r.json()["request_id"] == "abc-123"


def test_request_id_generated_when_missing():
    r = post([row()])
    uuid.UUID(r.headers["X-Request-ID"])   # raises if not a UUID


def test_request_id_on_error():
    r = post([row(hour=99)], headers={"X-Request-ID": "err-1"})
    assert r.status_code == 422
    assert r.headers["X-Request-ID"] == "err-1"
    assert r.json()["request_id"] == "err-1"
    r2 = post([row(hour=99)])
    assert r2.json()["request_id"] == r2.headers["X-Request-ID"]


# metrics / health / 500
def test_metrics_format_and_not_self_counted():
    post([row()])
    text = client.get("/metrics").text
    assert re.search(r'eta_requests_total\{path="/v1/models/eta:predict",status="200"\} \d+', text)
    assert 'eta_request_latency_seconds_bucket{le="+Inf"}' in text
    assert "eta_request_latency_seconds_sum" in text
    assert "eta_request_latency_seconds_count" in text
    client.get("/metrics")
    assert 'path="/metrics"' not in client.get("/metrics").text


def test_metrics_count_increases():
    def count():
        m = re.search(r'eta_requests_total\{path="/healthz",status="200"\} (\d+)',
                      client.get("/metrics").text)
        return int(m.group(1)) if m else 0
    before = count()
    client.get("/healthz")
    assert count() == before + 1


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": eta_app.MODEL_VERSION}


def test_generic_500_hides_internals(monkeypatch):
    class Boom:
        def predict(self, X):
            raise RuntimeError("SECRET stack detail")
    monkeypatch.setattr(eta_app, "model", Boom())
    r = post([row()], headers={"X-Request-ID": "boom-1"})
    assert r.status_code == 500
    assert "SECRET" not in r.text and "Traceback" not in r.text
    assert r.headers["X-Request-ID"] == "boom-1"
