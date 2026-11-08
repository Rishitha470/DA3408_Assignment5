"""shadow_eta.py -- Part B3: send the same 200 single-row requests to prod (5101) and candidate (5102).

Start the servers first (two terminals, from the repo root):
    mlflow models serve -m "models:/eta-model@prod"      -p 5101 --env-manager local
    mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local
Then:
    python partB/shadow_eta.py | tee partB/shadow_output.txt
"""
import argparse
import os
import time

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]


def call(sess, url, row):
    t0 = time.perf_counter()
    r = sess.post(url, json={"dataframe_records": [row]}, timeout=30)
    ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    out = r.json()["predictions"][0]
    return out["eta_minutes"], out["model_version"], ms


def p95(xs):
    xs = sorted(xs)
    return xs[int(0.95 * len(xs)) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", default="http://127.0.0.1:5101/invocations")
    ap.add_argument("--cand", default="http://127.0.0.1:5102/invocations")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()

    rows = pd.read_csv(os.path.join(ROOT, "data", "eta_fresh.csv"))[FEATURES].head(a.n).to_dict("records")
    sp, sc = requests.Session(), requests.Session()
    for s, u in ((sp, a.prod), (sc, a.cand)):          # warm-up, not measured
        call(s, u, rows[0])

    res = []
    for row in rows:                                     # identical request to both, interleaved
        pp, pv, pms = call(sp, a.prod, row)
        cp, cv, cms = call(sc, a.cand, row)
        res.append(dict(prod=pp, cand=cp, prod_ms=pms, cand_ms=cms, prod_v=pv, cand_v=cv))
    df = pd.DataFrame(res)
    diff = (df["prod"] - df["cand"]).abs()

    print(f"requests sent to each server : {len(df)}")
    print(f"versions answering           : prod={df.prod_v.unique().tolist()} cand={df.cand_v.unique().tolist()}")
    print(f"(i)  mean |prod - cand|       : {diff.mean():.2f} min")
    print(f"(ii) share with |diff| > 10   : {100 * (diff > 10).mean():.1f} %")
    print(f"(iii) p95 latency prod        : {p95(df.prod_ms.tolist()):.1f} ms")
    print(f"     p95 latency candidate    : {p95(df.cand_ms.tolist()):.1f} ms")
    print(f"     max |diff|               : {diff.max():.1f} min")


if __name__ == "__main__":
    main()
