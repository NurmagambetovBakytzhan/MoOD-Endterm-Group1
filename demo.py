"""Live demo for the defense: replay clean -> 10% missing -> clean test batches through the
controller and print every decision and adaptation event (MAPE-K) as it happens.

    python demo.py                 # missing values
    python demo.py --kind noise    # Gaussian noise

Needs the fitted models in models/ (python src/experiment.py creates them).
Labels are only used AFTER each decision, to print how well the batch went.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import joblib                       # noqa: E402
import numpy as np                  # noqa: E402
from sklearn.metrics import f1_score   # noqa: E402

import config as C                  # noqa: E402
from controller import AdaptiveController   # noqa: E402
from data import Splits             # noqa: E402
from degrade import degrade, seed_for       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=C.KINDS, default="missing")
args = ap.parse_args()

M = json.loads((C.RESULTS / "metrics.json").read_text())
d = Splits()
models = {k: joblib.load(C.MODELS / f"{k}.joblib") for k in C.POOL}
std, var = d.X_train.std(0), d.X_train.var(0)
w = (M["weights"]["a"], M["weights"]["b"], M["weights"]["c"])
ctrl = AdaptiveController(models, M["valA_table"], w, M["band_edges"], var)
y = d.test_labels()                 # for the after-the-fact score only

print(f"weights a={w[0]} b={w[1]} c={w[2]} | static model = {M['static_model']}\n")
blocks = np.array_split(np.random.default_rng(C.SEED).permutation(len(y)), 9)
plan = [("clean", 0.0)] * 3 + [(args.kind, 0.10)] * 3 + [("clean", 0.0)] * 3
for bi, ((k, r), idx) in enumerate(zip(plan, blocks)):
    X = degrade(d.X_test[idx], k, r, seed_for("replay", k, r, bi), std)
    n_events = len(ctrl.events)
    pred, _, info = ctrl.process(X, batch_id=bi + 1)
    f1 = f1_score(y[idx], pred, average="macro")
    print(f"batch {bi + 1}: data={C.condition_name(k, r):10s} missing={info['signals']['missing_rate']:.3f} "
          f"noise={info['signals']['noise_signal']:6.2f} -> band {info['state']:12s} model {info['model']:4s} "
          f"| macro F1 {f1:.3f} | {info['inference_ms']:.0f} ms")
    if len(ctrl.events) > n_events:
        e = ctrl.events[-1]
        print(f"   ADAPTATION  trigger : {e['trigger']}\n"
              f"               previous: {e['previous_state']}\n"
              f"               action  : {e['action']}\n"
              f"               new     : {e['new_state']}\n"
              f"               outcome : {e['outcome']}")
print(f"\n{len(ctrl.events)} adaptation events")
