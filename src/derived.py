"""Derived numbers for the beginner explanations (results/derived.json).

Nothing new is measured here. The script only combines values already in results/metrics.json
(totals, the S(m) calculation written out step by step) and shows one real feature row
before and after damage, so the explanations can use concrete numbers that trace back to results/.

    python src/derived.py
"""
import json

import numpy as np

import config as C
from controller import multi_criteria_scores, normalise
from data import Splits
from degrade import degrade, seed_for


def main():
    M = json.loads((C.RESULTS / "metrics.json").read_text())
    P = M["data"]["partitions"]
    out = {"n_total_used": sum(v["n"] for v in P.values()),
           "n_vulnerable_total": sum(v["n_vulnerable"] for v in P.values())}
    t = P["test"]
    out["test_safe"] = t["n"] - t["n_vulnerable"]
    out["test_safe_per_vulnerable"] = round(out["test_safe"] / t["n_vulnerable"], 1)

    # Every policy on the test set, written as "found / missed / false alarms / flagged in total"
    out["counts"] = {}
    for cond in ("clean", "missing_10", "noise_10"):
        out["counts"][cond] = {}
        for pol in ("static_baseline", "new_method_alone", "adaptive"):
            v = M["test_sweep"][cond][pol]
            out["counts"][cond][pol] = {"found": v["tp"], "missed": v["fn"], "false_alarms": v["fp"],
                                        "flagged": v["tp"] + v["fp"]}
    mid = M["midterm_reference_test"]["codebert_finetune"]
    out["midterm_codebert"] = {"found": mid["tp"], "missed": mid["fn"], "false_alarms": mid["fp"],
                               "flagged": mid["tp"] + mid["fp"]}

    # S(m) step by step for every band: raw F1, R, E -> normalised -> S
    w = (M["weights"]["a"], M["weights"]["b"], M["weights"]["c"])
    out["s_worked"] = {}
    for band, cell in M["valA_table"].items():
        f1 = normalise({m: v["f1"] for m, v in cell.items()})
        r = normalise({m: v["r"] for m, v in cell.items()})
        e = normalise({m: v["e"] for m, v in cell.items()})
        s = multi_criteria_scores(cell, w)
        out["s_worked"][band] = {m: {"f1_raw": cell[m]["f1"], "r_raw": cell[m]["r"], "e_raw": cell[m]["e"],
                                     "f1_norm": round(f1[m], 3), "r_norm": round(r[m], 3),
                                     "e_norm": round(e[m], 3), "S": round(s[m], 3),
                                     "a_term": round(w[0] * round(f1[m], 3), 3),
                                     "b_term": round(w[1] * round(r[m], 3), 3),
                                     "c_term": round(w[2] * round(e[m], 3), 3)} for m in cell}

    # One real test row: its first 6 feature values clean, with 10% missing and with 10% noise
    d = Splits()
    std = d.X_train.std(0)
    row = d.X_test[:200]
    miss = degrade(row, "missing", 0.10, seed_for("test", "missing", 0.10), std)
    noise = degrade(row, "noise", 0.10, seed_for("test", "noise", 0.10), std)
    i = int(np.argmax(np.isnan(miss[:, :6]).any(1) & (noise[:, :6] != row[:, :6]).any(1)))
    out["example_row"] = {"test_row_index": i,
                          "clean": [round(float(x), 3) for x in row[i, :6]],
                          "missing_10": [None if np.isnan(x) else round(float(x), 3) for x in miss[i, :6]],
                          "noise_10": [round(float(x), 3) for x in noise[i, :6]],
                          "train_mean": [round(float(x), 3) for x in d.X_train.mean(0)[:6]]}
    (C.RESULTS / "derived.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("n_total_used", "counts", "midterm_codebert", "example_row")}, indent=1))
    print(json.dumps(out["s_worked"]["noise:mid"], indent=1))


if __name__ == "__main__":
    main()
