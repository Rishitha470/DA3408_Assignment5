# Assignment 5

## Machine

I ran everything inside an Ubuntu VM (VirtualBox) on my laptop.

| | |
|---|---|
| Host CPU | Intel Core i5-1235U (12th gen) |
| CPUs given to the VM | 4 |
| RAM in the VM | 5.3 GiB, plus 3.8 GiB swap |
| OS | Ubuntu 26.04 LTS, x86_64 |
| Python | 3.12.16 (in a venv made with uv) |

Ubuntu 26.04 comes with Python 3.14, but I wasn't sure Ray supports it yet, so I used 3.12 for the
whole project. For Part C, Ray is started with `num_cpus=2`.

## Part A - REST service

### A1/A2

`pytest -q partA` -> 20 passed (1 warning) in 2.29 s.

### A3.1 Load test

v1 model, batch size 1, 4 seconds per run. One uvicorn process, and the load generator was running
in the same VM. The raw output is in `partA/loadtest_results.json`.

| concurrency | requests | rps | p50 ms | p95 ms | p99 ms | errors |
|---|---|---|---|---|---|---|
| 1 | 587 | 146.8 | 5.7 | 10.6 | 22.8 | 0 |
| 2 | 843 | 210.8 | 8.9 | 13.5 | 19.0 | 0 |
| 4 | 786 | 196.5 | 18.9 | 33.5 | 44.9 | 0 |
| 8 | 505 | 126.2 | 58.6 | 120.4 | 152.1 | 0 |
| 16 | 441 | 110.2 | 144.1 | 254.4 | 343.7 | 0 |

### A3.2 Saturation point and capacity (SLO: p95 <= 80 ms)

Going from concurrency 1 to 2, throughput goes up from 147 to 211 rps. After that it doesn't go up
any more, so I'd say the service saturates at around concurrency 2, at about 210 rps. From there on,
only the latency grows: p50 goes 8.9, 18.9, 58.6, 144 ms. The requests are just waiting in a queue.

I checked this with Little's Law (L = throughput x latency). I don't have the mean latency, so I used
p50 instead:

- concurrency 4: 196.5 rps x 0.0189 s = 3.7 requests in the system (close to 4)
- concurrency 16: 110.2 rps x 0.144 s = 15.9 (close to 16)

So all the extra clients are sitting in the queue, not being served faster.

Throughput even goes down at 8 and 16. I think this is because the load generator and the server
share the same 4 vCPUs, so more client threads take CPU away from the server (and there is more GIL
contention). I didn't measure this separately though.

Capacity under the SLO: about 210 rps, from the concurrency 2 row (p95 = 13.5 ms). Concurrency 4 is
also under 80 ms (33.5 ms) but gives fewer rps. At concurrency 8 the p95 is 120 ms, which breaks
the SLO.

### A3.3 Cost per row

Concurrency 1, 4 seconds each:

| batch | requests | rps | p50 ms | p95 ms | ms per row | rows/s |
|---|---|---|---|---|---|---|
| 1 | 594 | 148.5 | 5.8 | 12.6 | 5.8 | ~149 |
| 100 | 490 | 122.5 | 7.0 | 15.4 | 0.07 | ~12,250 |

(ms per row = p50 / batch size)

Sending 100 rows only took about 1.2 ms longer than sending 1 row, so per row it is around 80 times
cheaper. Most of the time is a fixed cost that is paid once per request no matter how many rows
there are: the HTTP round trip, the middleware (request id and metrics), making the DataFrame and
calling `model.predict()`. The part that grows with the number of rows is small: validating and
parsing each row, and the Ridge prediction itself, which is just a vectorised dot product.

### A3.4 Trying to double capacity

My change: run uvicorn with 2 worker processes instead of 1, so two requests can really run in
parallel and the GIL of one process is not the limit.

```
uvicorn --app-dir partA eta_app:app --port 8000 --workers 2
```

I ran the same load test again (raw output in `partA/loadtest_workers2.json`):

| concurrency | rps (1 worker) | rps (2 workers) | p95 ms (1 worker) | p95 ms (2 workers) |
|---|---|---|---|---|
| 1 | 146.8 | 107.5 | 10.6 | 19.5 |
| 2 | 210.8 | 143.8 | 13.5 | 28.4 |
| 4 | 196.5 | 137.0 | 33.5 | 76.5 |
| 8 | 126.2 | 96.2 | 120.4 | 225.6 |
| 16 | 110.2 | 100.0 | 254.4 | 312.4 |

Before: about 211 rps. After: about 144 rps (best row that still meets the SLO, concurrency 2).

So it did not double. It actually got about 30% worse. My VM only has 4 vCPUs and the load
generator runs in the same VM, so the two workers and the client threads are all fighting for the
same cores. The second process also needs more memory, and the VM was already using some swap.
The concurrency 1 row also got slower (147 to 108 rps), even though a single client can't use two
workers at once, so I think part of the drop is just noise in the VM between runs. I couldn't run
the load generator on a different machine, so I can't separate these two effects. I expect a second
worker would help on a machine with more free cores, or with the client running somewhere else.

### A3.5 Why p95/p99 and not the mean?

The mean hides the slow requests. At concurrency 8 my p50 was 59 ms but the p99 was 152 ms, and a few
slow requests barely change the average. Since 1 in 20 or 1 in 100 requests is still a lot of users,
the percentiles tell us what the slowest users actually get, which is what an SLO should protect.

## Part B - MLflow

### B1 Registry

| version | alias | bundle |
|---|---|---|
| 1 | prod | v1 (Ridge) |
| 2 | candidate | v2 (GradientBoosting) |

Both versions are registered as `eta-model` in a SQLite store (`sqlite:///mlflow.db`). Each one is a
custom pyfunc logged with a signature, an input example and pinned pip requirements.

### B2 Promotion gate

From `partB/gate_output.txt`:

```
thresholds: defaults
prod      : {'mae': 11.955, 'mae_rush': 19.68, 'mae_rain': 11.623, 'p95_ms': 8.267}
candidate : {'mae': 6.105, 'mae_rush': 8.58, 'mae_rain': 6.285, 'p95_ms': 7.68}
criteria  : {'mae_gain': True, 'latency_p95': True, 'no_rush_regression': True, 'no_rain_regression': True}
rel_gain  : 0.4893   PROMOTE = True

thresholds: {'min_rel_gain': 0.6}
prod      : {'mae': 11.955, 'mae_rush': 19.68, 'mae_rain': 11.623, 'p95_ms': 2.293}
candidate : {'mae': 6.105, 'mae_rush': 8.58, 'mae_rain': 6.285, 'p95_ms': 1.957}
criteria  : {'mae_gain': False, 'latency_p95': True, 'no_rush_regression': True, 'no_rain_regression': True}
rel_gain  : 0.4893   PROMOTE = False
```

With the default thresholds v2 gets promoted. Its MAE is 49% lower than v1's, and it is also better
on both slices (rush hour 8.58 vs 19.68 min, rain 6.29 vs 11.62 min). With `min_rel_gain=0.60` it
gets blocked, and the only criterion that fails is the MAE gain, because 49% is less than 60%.

For the slice check I compare relatively: the candidate's slice MAE must be at most
prod's slice MAE x (1 + max_slice_regression).

One thing I noticed: the p95 latency was very different between the two runs (7.68 ms vs 1.96 ms for
the same model). I think the first run included some warm-up and VM noise. In that run the
candidate was not far from the 10 ms limit, so on a busy machine the latency check could fail
randomly.

`pytest -q partB` -> 9 passed (1 warning) in 3.25 s.

### B3 Shadow test

I sent the same 200 single-row requests (the first 200 rows of `data/eta_fresh.csv`) to both servers,
one after the other. Prod always answered as v1 and the candidate as v2. Output is in
`partB/shadow_output.txt`.

| metric | value |
|---|---|
| mean absolute difference | 9.48 min |
| requests differing by more than 10 min | 35.0% |
| p95 latency, prod | 30.3 ms |
| p95 latency, candidate | 28.2 ms |
| biggest difference | 51.7 min |

I would promote v2. The two models disagree quite a lot (9.5 minutes on average, and more than 10
minutes for 35% of requests), but the gate on 2,000 fresh rows showed that v2 is the more accurate
one (MAE 6.1 vs 12.0 min, and better on rush hour and rain), and it is just as fast (p95 28 vs 30 ms).
Since about a third of customers would see their ETA change by more than 10 minutes, I'd still roll
it out as a canary first instead of switching everyone at once.

Moving the `prod` alias doesn't change what a running server returns, because
`mlflow models serve -m models:/eta-model@prod` only looks up the alias once, when it starts. It
gets the version number, downloads that version and keeps the model in memory. After that it never
checks the registry again, so the alias is just a pointer that the running server doesn't see.

Two ways to switch a running service to the new version without dropping requests:

1. Rolling / blue-green restart: start new server instances that load the alias (now pointing to v2),
   wait until their health check is OK, move the load balancer to them, and let the old instances
   finish their in-flight requests before shutting them down.
2. Hot reload inside the service: a background thread checks the alias every few seconds. When it
   changes, it loads the new version next to the old one and swaps the model reference in one step,
   so requests that already started finish on the old model.

## Part C - Ray Serve

### C2 Verification

From `partC/verify_output.txt`. Ray was started with 2 CPUs, and I used 1000 customer ids
(`cust-00000` to `cust-00999`):

```
Ray CPUs: 2.0   CPU per replica: 0.25
Candidate autoscaling_config: {'min_replicas': 1, 'max_replicas': 3, 'target_ongoing_requests': 2, 'upscale_delay_s': 5, 'downscale_delay_s': 60}

(a) weight=0.2: 0.208 of 1000 customers on v2 (allowed 0.16-0.24)
    PASS
(b) second call for 200 customers: 0 changed arm
    PASS
(c) after redeploying the identical app: 0 of 200 changed arm
    PASS
(d) weight 0.2 -> 0.5: v2 share now 0.520; 208 former v2 customers, 0 moved back to v1
    PASS
(e) X-Beta: 1 for 50 v1 customers -> 50/50 served by v2; without header still v1: True
    PASS

ALL CHECKS PASSED
```

### C3.1 Why not Python's hash()?

For strings, Python's `hash()` uses a random seed that is different in every process
(PYTHONHASHSEED). So the same customer id would get a different hash in each replica and after every
restart, and the customer would keep jumping between v1 and v2. That breaks stickiness, and checks
(b) and (c) would fail. SHA-256 always gives the same result for the same id, in any process, on any
machine.

### C3.2 Why stickiness matters

For the product: v1 and v2 give quite different ETAs (9.5 min apart on average in B3). If a customer
refreshed the tracking page and got the other model, their ETA would jump around, which looks broken
and makes people trust the app less.

For the experiment: if each customer only ever sees one model, the two groups are clean and I can
compare things per customer, like late deliveries, complaints or ETA error. If requests were split
randomly, every customer would see both models, and I couldn't say which model caused a difference.

### C3.3 Autoscaling settings

One prediction only takes a few milliseconds and each replica only has 0.25 CPU, so I set
`target_ongoing_requests=2`. That way a new replica is added as soon as requests start to queue,
before the latency gets bad. `upscale_delay_s=5` reacts quickly to a burst, and `downscale_delay_s=60`
is longer so the replicas don't keep going up and down when traffic is uneven. `max_replicas=3` comes
from the CPU budget: router 0.25 + prod 2 x 0.25 + candidate 3 x 0.25 = 1.5 CPUs, which fits in 2 CPUs
with some room left for Ray itself, and a 10-20% canary shouldn't need more than that. I didn't
actually load the candidate enough to make it scale, so these numbers are based on reasoning, not on
measurements.

## Part D - Release gate

### Smoke test

Against my Part A server (v1). Output is also in `partD/smoke_output.txt`:

```
[PASS] valid request returns predictions      status=200 predictions=[62.1, 165.2]
[PASS] model_version matches                  got=v1 expected=v1
[PASS] sanity: longer distance not shorter    10 km -> 36.3 min, 60 km -> 165.2 min
[PASS] sanity: heavier traffic not shorter    traffic 0.1 -> 105.1 min, 0.9 -> 139.3 min
[PASS] sanity: more stops not shorter         2 stops -> 53.4 min, 15 stops -> 109.7 min
[PASS] invalid input -> 422                   hour=25 / infeasible / empty batch -> [422, 422, 422]
[PASS] batch order preserved                  batch=[23.4, 242.6, 87.9] singles=[23.4, 242.6, 87.9]
[PASS] latency p95 within limit               p95=9.9 ms over 50 requests (limit 80.0)

8/8 checks passed -> RELEASE OK
exit=0
```

Against the Ray canary from Part C, forcing v2 with the `X-Beta: 1` header
(`--ray --beta --expect-version v2`):

```
[PASS] valid request returns predictions      status=200 predictions=[64.0, 143.1]
[PASS] model_version matches                  got=v2 expected=v2
[PASS] sanity: longer distance not shorter    10 km -> 37.5 min, 60 km -> 143.1 min
[PASS] sanity: heavier traffic not shorter    traffic 0.1 -> 88.1 min, 0.9 -> 151.0 min
[PASS] sanity: more stops not shorter         2 stops -> 55.7 min, 15 stops -> 109.6 min
[PASS] invalid input -> 422                   hour=25 / infeasible / empty batch -> [422, 422, 422]
[PASS] batch order preserved                  batch=[26.5, 237.1, 88.7] singles=[26.5, 237.1, 88.7]
[PASS] latency p95 within limit               p95=67.5 ms over 50 requests (limit 80.0)

8/8 checks passed -> RELEASE OK
exit=0
```

The p95 through Ray (67.5 ms) is a lot higher than through the plain FastAPI app (9.9 ms). Every
request goes through Ray's HTTP proxy, then the router replica, then the model replica, and each
replica only has 0.25 CPU. It still passes, but it's quite close to the 80 ms limit.

### Abort criteria for a 10% canary of v2

| # | metric | threshold | window |
|---|---|---|---|
| 1 | HTTP 5xx error rate on the v2 arm | above 1%, or more than 2x the v1 rate | rolling 5 min |
| 2 | p95 latency on the v2 arm | above 80 ms (the SLO) | 10 min, checked every minute |
| 3 | ETA error (MAE against actual delivery time) for v2 customers' completed deliveries | more than 5% worse than v1 customers | 1 hour, at least 200 completed deliveries |
| 4 | v2 predictions out of range (<= 0 or > 600 min), or late deliveries (actual > ETA + 15 min) | more than 0.5% out of range, or late-delivery rate 3 points above v1 | 15 min for out of range, 2 hours for late deliveries |

If any of these trigger, I would set the canary weight back to 0. Because the routing is sticky,
only the customers who were on v2 go back to v1, and nobody else is affected.

## Not tested

- I only ran the code on Ubuntu 26.04 in a VirtualBox VM, with Python 3.12. I didn't try the system
  Python 3.14 (not sure Ray supports it), and I didn't try macOS or Windows.
- The load generator ran in the same VM as the server, so they shared the 4 vCPUs. All the A3
  numbers include that.
- I didn't test the candidate's autoscaling under load. `verify_ray.py` sends one request at a time,
  so the candidate never needed more than one replica, and I didn't use `extra_work_ms`.
- I didn't run the smoke test against the MLflow servers from Part B, because they take a different
  request format (`dataframe_records`).

## Sources

- `eta_data.py`, `load_test.py` and `requirements.txt` are the starter files from the course, not changed.
- Part A: ideas from `Lecture 10 -- REST_API_Serving_Exercise.ipynb` (FastAPI, Pydantic validation,
  Prometheus metrics, load testing).
- Part B: ideas from `Lecture 10 -- MLflow_Serving_Exercise.ipynb` and the `MLflow/` exercises
  (custom pyfunc, registry and aliases, `mlflow models serve`).
- Part C: ideas from `Lecture 10 -- Ray_Serve_Exercise.ipynb` (deployments, FastAPI ingress,
  autoscaling config, fractional CPUs).
