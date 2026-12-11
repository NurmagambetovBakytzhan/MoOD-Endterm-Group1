"""AdaptiveController: multi-criteria model selection under data degradation (MAPE-K loop).

For every incoming batch (no labels are given to the controller):
  Monitor  - measure batch signals: missing-feature rate, and a noise signal
             (mean over features of batch variance / training variance, minus 1)
  Analyze  - map the signals to a quality band with validation-defined edges
             (clean / low / mid / high, separately for 'missing' and 'noise')
  Plan     - pick the model with the highest S(m) = a*F1 + b*R + c*E for that band;
             F1, R and E come from val-A, the weights (a, b, c) were fixed on val-B
  Execute  - score the batch with the chosen model and its band threshold; if the
             (band, model) state changed, record an adaptation event
  Knowledge- configuration, data version, score table and the event history (knowledge.json)
"""
import json
import time

import numpy as np

from config import BANDS


def batch_signals(X: np.ndarray, train_var: np.ndarray) -> dict:
    """Label-free signals of one batch."""
    missing_rate = float(np.isnan(X).mean())
    with np.errstate(all="ignore"):
        var = np.nanvar(X, axis=0)
    noise_signal = float(np.nanmean(var / train_var) - 1.0)
    return {"missing_rate": round(missing_rate, 5), "noise_signal": round(noise_signal, 5)}


def to_band(value: float, edges) -> str:
    """edges = [e1, e2, e3] -> clean / low / mid / high."""
    for name, edge in zip(BANDS, edges):
        if value < edge:
            return name
    return BANDS[-1]


def normalise(values: dict) -> dict:
    """Min-max normalise a {model: value} dict to [0, 1]; equal values -> 1 for all."""
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-12:
        return {k: 1.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def multi_criteria_scores(table_cell: dict, weights) -> dict:
    """S(m) for every model in one (kind, band) cell of the validation table."""
    a, b, c = weights
    f1 = normalise({m: v["f1"] for m, v in table_cell.items()})
    r = normalise({m: v["r"] for m, v in table_cell.items()})
    e = normalise({m: v["e"] for m, v in table_cell.items()})
    return {m: a * f1[m] + b * r[m] + c * e[m] for m in table_cell}


def state_key(kind: str, band: str) -> str:
    return "clean" if band == "clean" else f"{kind}:{band}"


class AdaptiveController:
    def __init__(self, models: dict, table: dict, weights, edges: dict, train_var: np.ndarray,
                 adapt_threshold: bool = True, enabled: bool = True, fixed_model: str = None):
        """
        models    {key: fitted PoolModel}
        table     {state_key: {model: {"f1", "r", "e", "threshold", "threshold_clean"}}} from val-A
        weights   (a, b, c), nonnegative, sum 1, fixed on val-B
        edges     {"missing": [..3 edges..], "noise": [..3 edges..]} from validation
        enabled   False = adaptation disabled (always `fixed_model` with its clean threshold)
        """
        self.models, self.table, self.weights = models, table, tuple(weights)
        self.edges, self.train_var = edges, train_var
        self.adapt_threshold, self.enabled, self.fixed_model = adapt_threshold, enabled, fixed_model
        self.state = None            # (state_key, model)
        self.events = []             # adaptation history (Knowledge)
        self.batches_seen = 0

    # ---- M
    def monitor(self, X):
        return batch_signals(X, self.train_var)

    # ---- A
    def analyze(self, sig: dict):
        mb = to_band(sig["missing_rate"], self.edges["missing"])
        if mb != "clean":
            return "missing", mb
        nb = to_band(sig["noise_signal"], self.edges["noise"])
        if nb != "clean":
            return "noise", nb
        return "clean", "clean"

    # ---- P
    def plan(self, kind: str, band: str):
        key = state_key(kind, band)
        if not self.enabled:
            m = self.fixed_model
            return key, m, self.table["clean"][m]["threshold"], None
        scores = multi_criteria_scores(self.table[key], self.weights)
        # highest S(m); ties broken by validation F1 then by model order in the pool
        m = max(scores, key=lambda k: (round(scores[k], 9), self.table[key][k]["f1"]))
        thr = self.table[key][m]["threshold" if self.adapt_threshold else "threshold_clean"]
        return key, m, thr, {k: round(v, 4) for k, v in scores.items()}

    # ---- E (+ K)
    def process(self, X, batch_id=None):
        """Run one batch through M-A-P-E. Returns (predictions 0/1, scores, info dict)."""
        t0 = time.perf_counter()
        sig = self.monitor(X)
        kind, band = self.analyze(sig)
        key, model, thr, scores = self.plan(kind, band)
        t1 = time.perf_counter()
        p = self.models[model].score(X)
        pred = (p >= thr).astype(int)
        t2 = time.perf_counter()
        new_state = (key, model)
        info = {"batch": batch_id if batch_id is not None else self.batches_seen,
                "signals": sig, "state": key, "model": model, "threshold": round(float(thr), 6),
                "controller_ms": round(1000 * (t1 - t0), 3), "inference_ms": round(1000 * (t2 - t1), 3),
                "n_rows": int(len(X)), "n_flagged": int(pred.sum())}
        if self.enabled and self.state is not None and new_state != self.state:
            self.events.append({
                "batch": info["batch"],
                "trigger": f"band changed: {self.state[0]} -> {key} "
                           f"(missing_rate={sig['missing_rate']}, noise_signal={sig['noise_signal']})",
                "previous_state": {"band": self.state[0], "model": self.state[1]},
                "action": f"select argmax S(m) for band {key}: {model} (threshold {thr:.4f})",
                "new_state": {"band": key, "model": model},
                "S_scores": scores,
                "outcome": {"n_rows": info["n_rows"], "n_flagged": info["n_flagged"],
                            "inference_ms": info["inference_ms"]}})
        self.state = new_state
        self.batches_seen += 1
        return pred, p, info

    def knowledge(self, extra: dict = None) -> dict:
        k = {"weights": dict(zip(["a", "b", "c"], self.weights)), "edges": self.edges,
             "adapt_threshold": self.adapt_threshold, "table": self.table, "events": self.events}
        k.update(extra or {})
        return k

    def save_knowledge(self, path, extra: dict = None):
        path.write_text(json.dumps(self.knowledge(extra), indent=2))
