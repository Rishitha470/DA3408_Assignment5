"""test_gate.py -- unit tests for the pure decide() function (Part B2).   Run: pytest -q partB/test_gate.py"""
from eta_mlflow import decide

PROD = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 3.0}


def cand(**kw):
    c = {"mae": 9.0, "mae_rush": 11.0, "mae_rain": 10.0, "p95_ms": 4.0}   # clearly better
    c.update(kw)
    return c


def test_clearly_better_candidate_is_promoted():
    r = decide(PROD, cand())
    assert r["promote"] is True
    assert all(r["criteria"].values())


def test_gain_just_inside_threshold():
    # 3.1 % better than prod (needs >= 3 %)
    assert decide(PROD, cand(mae=9.69))["criteria"]["mae_gain"] is True


def test_gain_just_outside_threshold():
    # 2.9 % better -> not enough
    r = decide(PROD, cand(mae=9.71))
    assert r["criteria"]["mae_gain"] is False
    assert r["promote"] is False


def test_worse_candidate_rejected():
    assert decide(PROD, cand(mae=10.5))["promote"] is False


def test_latency_boundary():
    assert decide(PROD, cand(p95_ms=9.99))["criteria"]["latency_p95"] is True
    r = decide(PROD, cand(p95_ms=10.01))
    assert r["criteria"]["latency_p95"] is False and r["promote"] is False


def test_rush_slice_regression_boundary():
    # prod rush MAE 12.0 -> limit 12.6 with 5 % tolerance
    assert decide(PROD, cand(mae_rush=12.59))["criteria"]["no_rush_regression"] is True
    r = decide(PROD, cand(mae_rush=12.61))
    assert r["criteria"]["no_rush_regression"] is False and r["promote"] is False


def test_rain_slice_regression_blocks_even_with_big_overall_gain():
    # overall MAE 40 % better, but rain slice 10 % worse than prod -> blocked
    r = decide(PROD, cand(mae=6.0, mae_rain=12.1))
    assert r["criteria"]["mae_gain"] is True
    assert r["criteria"]["no_rain_regression"] is False
    assert r["promote"] is False


def test_custom_thresholds_are_respected():
    assert decide(PROD, cand(mae=9.0), min_rel_gain=0.60)["promote"] is False
    assert decide(PROD, cand(p95_ms=15.0), max_p95_ms=20.0)["promote"] is True


def test_decide_is_pure():
    p, c = dict(PROD), cand()
    decide(p, c)
    assert p == PROD and c == cand()
