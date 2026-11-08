"""eta_mlflow.py -- Part B: register both ETA models in MLflow and gate the promotion.

Run from the repo root:
    python partB/eta_mlflow.py register
    python partB/eta_mlflow.py gate                       # default thresholds
    python partB/eta_mlflow.py gate --min-rel-gain 0.60
Tracking URI comes from MLFLOW_TRACKING_URI (default: sqlite:///mlflow.db).
"""
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)   # eta_data.py lives in the repo root

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = "eta-model"
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]

# decide() does not need mlflow, so test_gate.py runs without a tracking server
try:
    import mlflow.pyfunc
    _Base = mlflow.pyfunc.PythonModel
except ImportError:
    _Base = object


class EtaPyfunc(_Base):
    """Wraps a joblib bundle {model, feature_columns, version}.
    Output: DataFrame with eta_minutes (1 decimal) and model_version."""

    def load_context(self, context):
        import joblib
        b = joblib.load(context.artifacts["bundle"])
        self.model, self.features, self.version = b["model"], b["feature_columns"], b["version"]

    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[self.features]
        preds = self.model.predict(X)
        return pd.DataFrame({"eta_minutes": [round(float(p), 1) for p in preds],
                             "model_version": self.version})


def _pinned_requirements():
    from importlib.metadata import version
    pkgs = ["mlflow", "scikit-learn", "pandas", "numpy", "joblib", "cloudpickle"]
    return [f"{p}=={version(p)}" for p in pkgs]


def register(data_dir=os.path.join(ROOT, "data")):
    import mlflow
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient
    import eta_data

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("swiftparcel-eta")
    client = MlflowClient()
    example = pd.read_csv(os.path.join(data_dir, "eta_train.csv"))[eta_data.FEATURES].head(5)

    versions = {}
    for tag in ("v1", "v2"):
        path = os.path.join(data_dir, f"eta_{tag}.joblib")
        wrapper = EtaPyfunc()
        # signature from an actual prediction of the wrapper
        class _Ctx: artifacts = {"bundle": path}
        wrapper.load_context(_Ctx())
        signature = infer_signature(example, wrapper.predict(None, example))
        with mlflow.start_run(run_name=f"eta-{tag}"):
            mlflow.log_param("bundle_version", tag)
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=EtaPyfunc(),
                artifacts={"bundle": path},
                code_paths=[os.path.abspath(__file__)],
                signature=signature,
                input_example=example,
                pip_requirements=_pinned_requirements(),
                registered_model_name=MODEL_NAME,
            )
        versions[tag] = info.registered_model_version

    client.set_registered_model_alias(MODEL_NAME, "prod", versions["v1"])
    client.set_registered_model_alias(MODEL_NAME, "candidate", versions["v2"])

    # search_model_versions() does not fill in aliases, so read them from the registered model
    alias_map = {}
    for alias, ver in client.get_registered_model(MODEL_NAME).aliases.items():
        alias_map.setdefault(str(ver), []).append(alias)
    rows = []
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        rows.append({"version": int(mv.version),
                     "aliases": ",".join(sorted(alias_map.get(str(mv.version), []))) or "-",
                     "bundle": client.get_run(mv.run_id).data.params.get("bundle_version", "?"),
                     "run_id": mv.run_id[:8]})
    table = pd.DataFrame(rows).sort_values("version")
    print(table.to_string(index=False))
    return versions


def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """Pure multi-criteria promotion decision. Slice regression is relative to prod's slice MAE."""
    rel_gain = (prod["mae"] - cand["mae"]) / prod["mae"]
    criteria = {
        "mae_gain": rel_gain >= min_rel_gain,
        "latency_p95": cand["p95_ms"] <= max_p95_ms,
        "no_rush_regression": cand["mae_rush"] <= prod["mae_rush"] * (1 + max_slice_regression),
        "no_rain_regression": cand["mae_rain"] <= prod["mae_rain"] * (1 + max_slice_regression),
    }
    return {"criteria": criteria, "promote": all(criteria.values()),
            "rel_gain": round(rel_gain, 4)}


def _evaluate(model, fresh, n_latency=200):
    from sklearn.metrics import mean_absolute_error
    import eta_data
    X, y = fresh[eta_data.FEATURES], fresh["eta_minutes"]
    pred = model.predict(X)["eta_minutes"].to_numpy()
    rush = fresh["hour"].isin(RUSH_HOURS).to_numpy()
    rain = (fresh["rain"] == 1).to_numpy()
    lat = []
    for i in range(n_latency):
        row = X.iloc[[i]]
        t0 = time.perf_counter()
        model.predict(row)
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    return {"mae": round(mean_absolute_error(y, pred), 3),
            "mae_rush": round(mean_absolute_error(y[rush], pred[rush]), 3),
            "mae_rain": round(mean_absolute_error(y[rain], pred[rain]), 3),
            "p95_ms": round(lat[int(0.95 * len(lat)) - 1], 3)}


def promotion_gate(**thresholds):
    import mlflow
    import eta_data
    mlflow.set_tracking_uri(TRACKING_URI)
    fresh = eta_data.make_data(2000, seed=99)
    prod_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@prod")
    cand_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@candidate")
    prod, cand = _evaluate(prod_model, fresh), _evaluate(cand_model, fresh)
    result = decide(prod, cand, **thresholds)
    print(f"thresholds: {thresholds or 'defaults'}")
    print(f"prod      : {prod}")
    print(f"candidate : {cand}")
    print(f"criteria  : {result['criteria']}")
    print(f"rel_gain  : {result['rel_gain']}   PROMOTE = {result['promote']}")
    return {"prod": prod, "candidate": cand, **result}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "gate"])
    ap.add_argument("--min-rel-gain", type=float)
    ap.add_argument("--max-p95-ms", type=float)
    ap.add_argument("--max-slice-regression", type=float)
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        th = {k: v for k, v in dict(min_rel_gain=a.min_rel_gain, max_p95_ms=a.max_p95_ms,
                                    max_slice_regression=a.max_slice_regression).items() if v is not None}
        promotion_gate(**th)
