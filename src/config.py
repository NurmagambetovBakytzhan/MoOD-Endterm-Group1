"""All settings of the endterm experiment in one place (paths, seed, degradation levels, bands).

Every script imports from here, so a value is changed in one file only.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]                    # .../ENDTERM MoOD
# The midterm project (warehouse + cached frozen CodeBERT embeddings).
# By default it is the parent folder; override with MOOD_MIDTERM_DIR=/path/to/MoOD
MIDTERM = Path(os.environ.get("MOOD_MIDTERM_DIR", ROOT.parent))
MIDTERM_WAREHOUSE = MIDTERM / "warehouse" / "vuln_dw.sqlite"
MIDTERM_EMB = MIDTERM / "results" / "embeddings"
MIDTERM_METRICS = MIDTERM / "results" / "metrics.json"

DATA = ROOT / "data"            # exported features (git-ignored) + meta.csv
MODELS = ROOT / "models"        # fitted models (git-ignored)
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
LOGS = RESULTS / "logs"

# ---------------------------------------------------------------- experiment
SEED = 42
SPLITS = ("train", "val", "test")
VAL_A_FRACTION = 0.5            # val is split 50/50: val-A (scores, thresholds) / val-B (adaptation stream)

# Degradation of the 768 feature values (labels are never changed)
RATES = [0.0, 0.05, 0.10, 0.20]
KINDS = ["missing", "noise"]    # missing: cell -> NaN (then train-mean imputation); noise: cell += N(0, s*std)
NOISE_SCALE = 4.0               # s: noise std = s x training std of that feature (1.0 had almost no effect on val-B, see README)

# Quality bands. The controller measures a signal on each batch and maps it to a band.
# Missing: the signal IS the missing rate, so the edges are the midpoints of 0/5/10/20%.
# Noise: the edges are calibrated on val-A (midpoints of the median signal at 0/5/10/20%).
BANDS = ["clean", "low", "mid", "high"]          # = rates 0%, 5%, 10%, 20%
MISSING_EDGES = [0.025, 0.075, 0.15]

BATCH_SIZE = 500                # batch size of the monitored stream (val-A calibration, test replay)
WEIGHT_STEP = 0.1               # grid step for (a, b, c) in S(m) = a*F1 + b*R + c*E
LATENCY_ROWS = 2000             # rows used to time inference (after one warm-up call)
LATENCY_REPEATS = 7             # median of 7 timings

POOL = ["rf", "svm", "mlp", "nn"]                 # nn = the new method (PyTorch)
NEW_METHOD = "nn"
MODEL_NAMES = {"rf": "Random Forest", "svm": "SVM (RBF)", "mlp": "MLPClassifier (midterm)",
               "nn": "PyTorch NN (new)"}


def condition_name(kind: str, rate: float) -> str:
    """'clean' or e.g. 'missing_10'."""
    return "clean" if rate == 0 else f"{kind}_{int(round(rate * 100))}"


def conditions():
    """The 7 evaluation conditions: clean + 3 rates x 2 kinds."""
    out = [("clean", 0.0)]
    for k in KINDS:
        out += [(k, r) for r in RATES if r > 0]
    return out
