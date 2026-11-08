"""smoke_eta.py -- Part D: release gate for an ETA endpoint. Exit code 0 = pass, 1 = fail.

  python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1
  python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v2 --ray --beta
--ray adds a customer_id to each request (Part C router); --beta sends X-Beta: 1 to force the candidate.
"""
import argparse
import math
import sys
import time

import requests

BASE = dict(distance_km=20.0, n_stops=4, hour=11, weekday=2, traffic_index=0.3, rain=0, weight_kg=8.0)


class Smoke:
    def __init__(self, a):
        self.a, self.s, self.results = a, requests.Session(), []
        self.headers = {"X-Beta": "1"} if a.beta else {}

    def post(self, rows):
        body = {"instances": rows}
        if self.a.ray:
            body["customer_id"] = "smoke-test"
        return self.s.post(self.a.url, json=body, headers=self.headers, timeout=10)

    def eta(self, **kw):
        r = self.post([dict(BASE, **kw)])
        r.raise_for_status()
        return r.json()["predictions"][0]

    def check(self, name, fn):
        try:
            ok, info = fn()
        except Exception as e:   # treat a crash as a failed check
            ok, info = False, f"{type(e).__name__}: {e}"
        self.results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name:38s} {info}")

    # checks
    def c_valid(self):
        r = self.post([BASE, dict(BASE, distance_km=60)])
        j = r.json()
        p = j.get("predictions", [])
        ok = r.status_code == 200 and len(p) == 2 and all(isinstance(x, (int, float)) and math.isfinite(x) and 0 < x < 2000 for x in p)
        return ok, f"status={r.status_code} predictions={p}"

    def c_version(self):
        v = self.post([BASE]).json().get("model_version")
        return v == self.a.expect_version, f"got={v} expected={self.a.expect_version}"

    def c_distance(self):
        short, long_ = self.eta(distance_km=10), self.eta(distance_km=60)
        return long_ >= short, f"10 km -> {short} min, 60 km -> {long_} min"

    def c_traffic(self):
        light, heavy = self.eta(distance_km=40, traffic_index=0.1), self.eta(distance_km=40, traffic_index=0.9)
        return heavy >= light, f"traffic 0.1 -> {light} min, 0.9 -> {heavy} min"

    def c_stops(self):
        few, many = self.eta(n_stops=2), self.eta(n_stops=15)
        return many >= few, f"2 stops -> {few} min, 15 stops -> {many} min"

    def c_invalid(self):
        codes = [self.post([dict(BASE, hour=25)]).status_code,
                 self.post([dict(BASE, distance_km=200, n_stops=30)]).status_code,
                 self.post([]).status_code]
        return all(c == 422 for c in codes), f"hour=25 / infeasible / empty batch -> {codes}"

    def c_order(self):
        rows = [dict(BASE, distance_km=d) for d in (5, 90, 30)]
        batch = self.post(rows).json()["predictions"]
        singles = [self.post([r]).json()["predictions"][0] for r in rows]
        return batch == singles, f"batch={batch} singles={singles}"

    def c_latency(self):
        lat = []
        for _ in range(50):
            t0 = time.perf_counter()
            self.post([BASE]).raise_for_status()
            lat.append((time.perf_counter() - t0) * 1000)
        lat.sort()
        p95 = lat[int(0.95 * len(lat)) - 1]
        return p95 <= self.a.max_p95_ms, f"p95={p95:.1f} ms over 50 requests (limit {self.a.max_p95_ms})"

    def run(self):
        self.check("valid request returns predictions", self.c_valid)
        self.check("model_version matches", self.c_version)
        self.check("sanity: longer distance not shorter", self.c_distance)
        self.check("sanity: heavier traffic not shorter", self.c_traffic)
        self.check("sanity: more stops not shorter", self.c_stops)
        self.check("invalid input -> 422", self.c_invalid)
        self.check("batch order preserved", self.c_order)
        self.check("latency p95 within limit", self.c_latency)
        passed = sum(self.results)
        print(f"\n{passed}/{len(self.results)} checks passed -> {'RELEASE OK' if all(self.results) else 'BLOCK RELEASE'}")
        return 0 if all(self.results) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--ray", action="store_true", help="add customer_id (Part C router)")
    ap.add_argument("--beta", action="store_true", help="send X-Beta: 1")
    sys.exit(Smoke(ap.parse_args()).run())
