"""eta_ray.py -- Part C: Ray Serve app with a sticky, customer-level canary.

Run (from the repo root):  python partC/eta_ray.py --weight 0.1
Then POST to http://127.0.0.1:8000/v1/models/eta:predict
    {"customer_id": "c-42", "instances": [{...7 features...}]}      (header X-Beta: 1 forces v2)
"""
import hashlib
import os
import time
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, model_validator
from ray import serve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1_PATH = os.path.join(ROOT, "data", "eta_v1.joblib")
V2_PATH = os.path.join(ROOT, "data", "eta_v2.joblib")

# CPU budget (must fit in 2 CPUs): router 0.25 + prod 2 x 0.25 + candidate max 3 x 0.25 = 1.5
CPU_PER_REPLICA = 0.25
AUTOSCALING = {
    "min_replicas": 1,
    "max_replicas": 3,
    "target_ongoing_requests": 2,
    "upscale_delay_s": 5,
    "downscale_delay_s": 60,
}


# validation (same rules as Part A)
class Delivery(BaseModel):
    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000)

    @model_validator(mode="after")
    def check_feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 with n_stops > 20")
        return self


class CanaryRequest(BaseModel):
    customer_id: str = Field(min_length=1)
    instances: List[Delivery] = Field(min_length=1, max_length=500)


# bucketing
def bucket(customer_id: str) -> float:
    """Stable value in [0, 1) for a customer id. Same id -> same value in every process and run."""
    h = hashlib.sha256(customer_id.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def choose_arm(customer_id: str, weight: float, beta: bool = False) -> str:
    # Customers with bucket < weight go to v2. Raising weight only ADDS customers to v2.
    return "v2" if beta or bucket(customer_id) < weight else "v1"


# deployments
@serve.deployment(ray_actor_options={"num_cpus": CPU_PER_REPLICA})
class EtaModel:
    def __init__(self, path: str, extra_work_ms: float = 0.0):
        b = joblib.load(path)                      # loaded once per replica
        self.model, self.features, self.version = b["model"], b["feature_columns"], b["version"]
        self.extra_work_ms = extra_work_ms

    def predict(self, rows: List[dict]) -> dict:
        if self.extra_work_ms > 0:                 # simulate a heavier model (to exercise autoscaling)
            time.sleep(self.extra_work_ms / 1000)
        X = pd.DataFrame(rows)[self.features]
        preds = [round(float(p), 1) for p in self.model.predict(X)]
        return {"predictions": preds, "model_version": self.version}


api = FastAPI(title="SwiftParcel ETA canary")


@serve.deployment(ray_actor_options={"num_cpus": CPU_PER_REPLICA})
@serve.ingress(api)
class Router:
    def __init__(self, prod, candidate, weight: float):
        self.prod, self.candidate, self.weight = prod, candidate, float(weight)

    @api.post("/v1/models/eta:predict")
    async def predict(self, req: CanaryRequest, request: Request):
        beta = request.headers.get("x-beta") == "1"
        arm = choose_arm(req.customer_id, self.weight, beta)
        handle = self.candidate if arm == "v2" else self.prod
        out = await handle.predict.remote([d.model_dump() for d in req.instances])
        out["arm"] = arm
        return out

    @api.get("/healthz")
    def healthz(self):
        return {"status": "ok", "weight": self.weight}


def build(weight=0.1, extra_work_ms=0.0):
    prod = EtaModel.options(name="EtaProd", num_replicas=2).bind(V1_PATH, extra_work_ms)
    cand = EtaModel.options(name="EtaCandidate", autoscaling_config=AUTOSCALING).bind(V2_PATH, extra_work_ms)
    return Router.bind(prod, cand, weight)


app = build()


if __name__ == "__main__":
    import argparse
    import ray
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", type=float, default=0.1)
    ap.add_argument("--extra-work-ms", type=float, default=0.0)
    a = ap.parse_args()
    ray.init(num_cpus=2)
    serve.run(build(a.weight, a.extra_work_ms), route_prefix="/")
    print(f"Serving on http://127.0.0.1:8000  (weight={a.weight}). Ctrl+C to stop.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        serve.shutdown()
