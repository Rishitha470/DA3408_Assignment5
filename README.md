# Assignment 5

This repo serves the delivery-time (ETA) model in four ways:

- Part A: a FastAPI REST service
- Part B: MLflow registry, a promotion gate and a shadow test
- Part C: a sticky canary with Ray Serve
- Part D: a smoke test to use as a release gate

My results and answers are in `REPORT.md`.

## What's in the folder

```
eta_data.py          starter file - makes data/ and the two models (v1 Ridge, v2 GBR)
load_test.py         starter file - load generator
requirements.txt
REPORT.md            results, answers, machine info, what I didn't test
AI_DISCLOSURE.md     how I used AI tools for this assignment
partA/  eta_app.py  test_eta_app.py  loadtest_results.json  loadtest_workers2.json
partB/  eta_mlflow.py  test_gate.py  shadow_eta.py  gate_output.txt  shadow_output.txt
partC/  eta_ray.py  verify_ray.py  verify_output.txt
partD/  smoke_eta.py  smoke_output.txt
```

`data/`, `mlflow.db` and `mlruns/` are not included. Step 1 creates them again.

All commands are run from inside the `Assignment5` folder (`cd Assignment5` after cloning), on Linux.
I used Ubuntu 26.04 with Python 3.12.

## 1. Setup

```bash
python3 -m venv .venv && source .venv/bin/activate     # needs Python 3.10 or newer
pip install -r requirements.txt
python eta_data.py
python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"
```

Ubuntu 26.04 has Python 3.14 by default and I wasn't sure Ray works with it, so I made the venv with
uv and Python 3.12 instead:

```bash
uv venv --python 3.12 ~/eta-venv && source ~/eta-venv/bin/activate
uv pip install -r requirements.txt
```

## 2. Part A - REST service

```bash
pytest -q partA
uvicorn --app-dir partA eta_app:app --port 8000      # terminal 1, serves v1
```

Quick test from terminal 2:

```bash
curl -s -X POST localhost:8000/v1/models/eta:predict -H 'Content-Type: application/json' \
  -d '{"instances":[{"distance_km":12,"n_stops":3,"hour":10,"weekday":2,"traffic_index":0.4,"rain":0,"weight_kg":5}]}'
curl -s localhost:8000/metrics | head -20
```

Load tests for A3:

```bash
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv \
  --concurrency 1 2 4 8 16 --duration 4 --out partA/loadtest_results.json
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv \
  --concurrency 1 --duration 4 --batch 1
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv \
  --concurrency 1 --duration 4 --batch 100
```

For A3.4 I restarted the server with two workers and ran the first load test again:

```bash
uvicorn --app-dir partA eta_app:app --port 8000 --workers 2
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv \
  --concurrency 1 2 4 8 16 --duration 4 --out partA/loadtest_workers2.json
```

To serve v2 instead of v1: `ETA_MODEL=data/eta_v2.joblib uvicorn --app-dir partA eta_app:app --port 8000`

## 3. Part B - MLflow

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
rm -rf mlflow.db mlruns          # start with an empty registry
pytest -q partB
python partB/eta_mlflow.py register
python partB/eta_mlflow.py gate | tee partB/gate_output.txt
python partB/eta_mlflow.py gate --min-rel-gain 0.60 | tee -a partB/gate_output.txt
```

If `MLFLOW_TRACKING_URI` isn't set, the script uses `sqlite:///mlflow.db` anyway, but
`mlflow models serve` needs it set to find the models. If you run `register` twice without deleting
the database you get versions 3 and 4.

Shadow test (three terminals, each with the variable above set):

```bash
mlflow models serve -m "models:/eta-model@prod" -p 5101 --env-manager local
mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local
python partB/shadow_eta.py | tee partB/shadow_output.txt
```

## 4. Part C - Ray Serve canary

```bash
python partC/verify_ray.py | tee partC/verify_output.txt
```

This starts Ray with 2 CPUs, deploys the app and runs checks (a) to (e). It takes a couple of minutes.

To just run the app on port 8000:

```bash
python partC/eta_ray.py --weight 0.1
```

Requests look like `{"customer_id": "c-42", "instances": [ {...} ]}`. Adding the header `X-Beta: 1`
forces v2. The response has an `"arm"` field that says `"v1"` or `"v2"`.

## 5. Part D - smoke test

```bash
# against Part A (server running)
python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1
# against Part C, forcing v2
python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v2 --ray --beta
echo $?          # 0 = OK to release, 1 = blocked
```

## How it works

Part A loads the model once when the app starts. Pydantic checks the ranges and the "infeasible" rule
(more than 150 km and more than 20 stops). One middleware adds the X-Request-ID header and records
the Prometheus metrics, and it skips /metrics so scraping doesn't count itself. If the model throws
an error, the client just gets a generic 500.

In Part B each joblib model is wrapped in a custom pyfunc. `decide()` is a plain function that
checks four things: overall MAE gain, p95 latency, and the rush-hour and rain slices.
`promotion_gate()` loads both aliases and evaluates them on fresh data.

In Part C the customer id is hashed with SHA-256 and turned into a number between 0 and 1. Customers
below the weight go to v2. The number is always the same for the same id, so customers stay on their
arm after a restart, and raising the weight only adds people to v2. Each replica uses 0.25 CPU, so at
most 1.5 CPUs are used, which fits on 2 cores.

Part D runs eight checks: a valid request, the model version, three model-sanity checks, a check
that bad input gets a 422, batch order and p95 latency. It exits with 0 or 1, so it can be used in a CI pipeline.
