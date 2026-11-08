"""verify_ray.py -- Part C2: deploy eta_ray on a 2-CPU Ray and check the sticky canary.

Run from the repo root:   python partC/verify_ray.py | tee partC/verify_output.txt
"""
import os
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ray
from ray import serve
from eta_ray import build, AUTOSCALING, CPU_PER_REPLICA

URL = "http://127.0.0.1:8000/v1/models/eta:predict"
ROW = dict(distance_km=12.0, n_stops=3, hour=10, weekday=2, traffic_index=0.4, rain=0, weight_kg=5.0)
IDS = [f"cust-{i:05d}" for i in range(1000)]
S = requests.Session()


def arm_of(cid, beta=False):
    headers = {"X-Beta": "1"} if beta else {}
    r = S.post(URL, json={"customer_id": cid, "instances": [ROW]}, headers=headers, timeout=30)
    r.raise_for_status()
    j = r.json()
    assert j["model_version"] == j["arm"], f"arm/version mismatch: {j}"
    return j["arm"]


def deploy(weight):
    serve.run(build(weight=weight), route_prefix="/")
    for _ in range(60):                       # wait until the HTTP route answers
        try:
            if S.post(URL, json={"customer_id": "warmup", "instances": [ROW]}, timeout=5).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError("deployment did not become ready")


def main():
    ray.init(num_cpus=2, runtime_env={"env_vars": {"PYTHONPATH": HERE}}, log_to_driver=False)
    print(f"Ray CPUs: {ray.cluster_resources().get('CPU')}   CPU per replica: {CPU_PER_REPLICA}")
    print(f"Candidate autoscaling_config: {AUTOSCALING}\n")

    # (a) share
    deploy(0.2)
    first = {cid: arm_of(cid) for cid in IDS}
    share = sum(a == "v2" for a in first.values()) / len(IDS)
    print(f"(a) weight=0.2: {share:.3f} of 1000 customers on v2 (allowed 0.16-0.24)")
    assert abs(share - 0.2) <= 0.04
    print("    PASS")

    # (b) stickiness on a second call
    sample = IDS[:200]
    changed = [c for c in sample if arm_of(c) != first[c]]
    print(f"(b) second call for 200 customers: {len(changed)} changed arm")
    assert not changed
    print("    PASS")

    # (c) redeploy the identical app
    serve.delete("default")
    deploy(0.2)
    changed = [c for c in sample if arm_of(c) != first[c]]
    print(f"(c) after redeploying the identical app: {len(changed)} of 200 changed arm")
    assert not changed
    print("    PASS")

    # (d) raise weight 0.2 -> 0.5
    deploy(0.5)
    second = {cid: arm_of(cid) for cid in IDS}
    was_v2 = [c for c in IDS if first[c] == "v2"]
    moved_back = [c for c in was_v2 if second[c] == "v1"]
    new_share = sum(a == "v2" for a in second.values()) / len(IDS)
    print(f"(d) weight 0.2 -> 0.5: v2 share now {new_share:.3f}; "
          f"{len(was_v2)} former v2 customers, {len(moved_back)} moved back to v1")
    assert not moved_back
    print("    PASS")

    # (e) header override, using customers that are on v1
    on_v1 = [c for c in IDS if second[c] == "v1"][:50]
    forced = [arm_of(c, beta=True) for c in on_v1]
    print(f"(e) X-Beta: 1 for 50 v1 customers -> {forced.count('v2')}/50 served by v2; "
          f"without header still v1: {all(arm_of(c) == 'v1' for c in on_v1)}")
    assert forced.count("v2") == 50
    print("    PASS")

    print("\nALL CHECKS PASSED")
    serve.shutdown()
    ray.shutdown()


if __name__ == "__main__":
    main()
