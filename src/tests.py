"""Mandatory model testing (spec: choose three checks; we run five).

 1. functional validity   - every model accepts degraded input (NaN) and returns valid scores;
                            the controller switches on a band change and logs all five fields
 2. inference performance - the controller's own decision time is small next to model inference
 3. data quality          - no partition overlap; degradation hits the requested rate; labels untouched
 4. reproducibility       - same seed -> same damage and same NN scores; selection map recomputable
 5. test discipline       - the test labels were read exactly once by the experiment

Uses train / val-A data and the saved models only (no test labels).
    python src/tests.py        # writes results/tests.json, exit code 1 on any failure
"""
import json
import sys
import time

import joblib
import numpy as np

import config as C
from controller import AdaptiveController
from data import Splits, quality_checks
from degrade import degrade
from models import PoolModel

results = []


def check(name, ok, detail):
    results.append({"check": name, "passed": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def main():
    M = json.loads((C.RESULTS / "metrics.json").read_text())
    d = Splits()
    models = {k: joblib.load(C.MODELS / f"{k}.joblib") for k in C.POOL}
    std, var = d.X_train.std(0), d.X_train.var(0)
    w = (M["weights"]["a"], M["weights"]["b"], M["weights"]["c"])

    # 1. functional validity
    Xm = degrade(d.X_valA[:500], "missing", 0.2, 1, std)
    ok = all((lambda p: len(p) == 500 and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1)
             (m.score(Xm)) for m in models.values())
    check("functional: models score NaN input", ok, "4 models, 500 rows with 20% NaN -> finite scores in [0,1]")
    ctrl = AdaptiveController(models, M["valA_table"], w, M["band_edges"], var)
    stream = [("clean", 0)] * 2 + [("missing", 0.10)] * 2 + [("clean", 0)] * 2
    for i, (k, r) in enumerate(stream):
        ctrl.process(degrade(d.X_valA[i * 400:(i + 1) * 400], k, r, 100 + i, std), batch_id=i)
    fields = {"trigger", "previous_state", "action", "new_state", "outcome"}
    ok = all(fields <= set(e) for e in ctrl.events) and \
        any(e["new_state"]["band"] == "missing:mid" for e in ctrl.events) and ctrl.state[0] == "clean"
    check("functional: adaptation event logged", ok,
          f"val-A stream clean-10% missing-clean -> {len(ctrl.events)} events, all with {sorted(fields)}"
          " (an event is logged on a band change; the model may stay the same)")

    # 2. inference performance
    Xb = d.X_valA[:500]
    t0 = time.perf_counter()
    for _ in range(20):
        ctrl.plan(*ctrl.analyze(ctrl.monitor(Xb)))
    decide_ms = 1000 * (time.perf_counter() - t0) / 20
    fastest = min(M["models"][k]["latency_ms_per_1000"] for k in C.POOL) / 2   # per 500 rows
    check("performance: controller overhead", decide_ms < 50,
          f"monitor+analyze+plan = {decide_ms:.2f} ms per 500-row batch (budget 50 ms; "
          f"fastest model inference about {fastest:.1f} ms per 500 rows)")

    # 3. data quality
    q = quality_checks(d)
    overlap = sum(q["code_hash_overlap"].values()) + \
        sum(v for k, v in q["feature_row_overlap"].items() if k.startswith("train"))
    check("data quality: no train leakage into val/test", overlap == 0,
          "code-hash overlap between all partitions + identical feature rows train vs val/test = 0")
    rates = {r: float(np.isnan(degrade(d.X_valA, "missing", r, 7, std)).mean()) for r in (0.05, 0.1, 0.2)}
    ok = all(abs(v - r) < 0.005 for r, v in rates.items())
    y_before = d.y_valA.copy()
    degrade(d.X_valA, "noise", 0.2, 7, std)
    check("data quality: degradation rate and labels", ok and np.array_equal(y_before, d.y_valA),
          f"measured missing rates {', '.join(f'{v:.4f}' for v in rates.values())}; labels unchanged")

    # 4. reproducibility
    same = np.array_equal(np.isnan(degrade(d.X_valA, "missing", 0.1, 5, std)),
                          np.isnan(degrade(d.X_valA, "missing", 0.1, 5, std)))
    nn1 = PoolModel("nn").fit(d.X_train, d.y_train, d.X_valA, d.y_valA)
    diff = float(np.abs(nn1.score(d.X_valA) - models["nn"].score(d.X_valA)).max())
    ctrl2 = AdaptiveController(models, M["valA_table"], w, M["band_edges"], var)
    sel = {s: ctrl2.plan(*(s.split(":") if s != "clean" else ("clean", "clean")))[1] for s in M["valA_table"]}
    check("reproducibility: seeds and selection", same and diff < 1e-5 and sel == M["weights"]["selection_map"],
          f"same mask for same seed: {same}; NN retrained with seed 42, max score difference {diff:.2e}; "
          "selection map recomputed from the stored table = stored map")

    # 5. test-label discipline
    n = M["run"]["test_labels_read"]
    check("test labels read once", n == 1, f"experiment read the test labels {n} time(s)")

    (C.RESULTS / "tests.json").write_text(json.dumps(results, indent=2))
    sys.exit(0 if all(r["passed"] for r in results) else 1)


if __name__ == "__main__":
    main()
