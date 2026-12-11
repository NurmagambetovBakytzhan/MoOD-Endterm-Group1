"""Endterm experiment, Group 1: multi-criteria adaptive model selection under data degradation.

Steps (test labels are read ONCE, in step 6):
 1. load features, train the pool (RF, SVM, MLP, new PyTorch NN) on train only
 2. time inference of every model -> efficiency E
 3. val-A: score every model under clean + 5/10/20% missing + 5/10/20% noisy features;
    per (kind, band) keep macro F1, retained F1 R, the F1-optimal threshold
 4. val-A: calibrate the noise-band edges from batch signals
 5. val-B (separate adaptation stream): grid-search the weights (a, b, c) of S(m)
 6. test: identical seeded degradations for every policy -> sweep + acceptance replay
    (clean -> 10% degraded -> clean), adaptation events, recovery, latency

    python src/experiment.py            # full run (~10-20 min on 16 CPU threads)
    python src/experiment.py --smoke    # tiny pipeline test, writes to results/smoke/
    python src/experiment.py --reuse    # reuse fitted models from models/
"""
import argparse
import itertools
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

import config as C
from controller import AdaptiveController, batch_signals, state_key, to_band
from data import Splits, quality_checks
from degrade import degrade, seed_for
from models import PoolModel

BAND_OF_RATE = {0.05: "low", 0.10: "mid", 0.20: "high"}


# ------------------------------------------------------------------ helpers
def best_threshold(y, p):
    """Threshold with the highest macro F1 (searched on validation data only)."""
    cands = np.unique(np.concatenate([np.quantile(p, np.linspace(0.5, 0.9995, 400)), [0.5]]))
    f1s = [f1_score(y, (p >= t).astype(int), average="macro", zero_division=0) for t in cands]
    i = int(np.argmax(f1s))
    return float(cands[i]), float(f1s[i])


def metrics(y, pred, p=None):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    out = {"accuracy": (tp + tn) / len(y),
           "precision": tp / (tp + fp) if tp + fp else 0.0,
           "recall": tp / (tp + fn) if tp + fn else 0.0,
           "f1_vulnerable": f1_score(y, pred, zero_division=0),
           "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
           "tn": tn, "fp": fp, "fn": fn, "tp": tp}
    if p is not None:
        out["pr_auc"] = float(average_precision_score(y, p))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def batches(n, size=C.BATCH_SIZE):
    """Consecutive index blocks of about `size` rows (the last small remainder is merged)."""
    k = max(1, round(n / size))
    return np.array_split(np.arange(n), k)


def run_controller(ctrl, X):
    """Stream X through the controller batch by batch. Returns predictions, scores, infos."""
    pred, p, infos = np.zeros(len(X), int), np.zeros(len(X)), []
    for bi, idx in enumerate(batches(len(X))):
        pr, sc, info = ctrl.process(X[idx], batch_id=bi)
        pred[idx], p[idx] = pr, sc
        infos.append(info)
    return pred, p, infos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--repeat", action="store_true", help="write to results/repeat/ (stability check)")
    args = ap.parse_args()
    out_dir = C.RESULTS / ("smoke" if args.smoke else "repeat") if (args.smoke or args.repeat) else C.RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    C.MODELS.mkdir(exist_ok=True)
    np.random.seed(C.SEED)
    t_start = time.time()

    # ---------------------------------------------------------------- 1. data + pool
    d = Splits()
    dq = quality_checks(d)
    (out_dir / "data_quality.json").write_text(json.dumps(dq, indent=2))
    if args.smoke:   # small stratified subsample of train, so the whole pipeline runs in ~1 min
        rng = np.random.default_rng(C.SEED)
        pos, neg = np.where(d.y_train == 1)[0], np.where(d.y_train == 0)[0]
        keep = np.sort(np.concatenate([rng.choice(pos, 100, False), rng.choice(neg, 1400, False)]))
        d.X_train, d.y_train = d.X_train[keep], d.y_train[keep]
    train_std = d.X_train.std(0).astype(np.float32)
    train_var = d.X_train.var(0).astype(np.float64)
    print("partitions:", d.summary(), flush=True)

    models = {}
    for key in C.POOL:
        path = C.MODELS / f"{key}{'_smoke' if args.smoke else ''}.joblib"
        if args.reuse and path.exists():
            models[key] = joblib.load(path)
        else:
            print(f"training {key} ...", flush=True)
            models[key] = PoolModel(key, smoke=args.smoke).fit(d.X_train, d.y_train, d.X_valA, d.y_valA)
            joblib.dump(models[key], path)
        print(f"  {key}: fit {models[key].fit_seconds} s", flush=True)

    # ---------------------------------------------------------------- 2. efficiency
    latency = {k: round(m.latency_ms_per_1000(d.X_valA, C.LATENCY_REPEATS, C.LATENCY_ROWS), 2)
               for k, m in models.items()}
    throughput = {k: round(1000.0 / v * 1000, 1) for k, v in latency.items()}   # rows per second
    # E uses log10(throughput): the models differ by orders of magnitude, and on a linear scale timer
    # noise of the fast models alone could change the selection (run 2 log). Min-max follows in S(m).
    eff = {k: round(float(np.log10(v)), 4) for k, v in throughput.items()}
    print("latency ms/1000 rows:", latency, flush=True)

    # ---------------------------------------------------------------- 3. val-A table
    table, valA_detail = {}, {}
    for kind, rate in C.conditions():
        cond = C.condition_name(kind, rate)
        Xc = degrade(d.X_valA, kind, rate, seed_for("valA", kind, rate), train_std)
        key = "clean" if rate == 0 else state_key(kind, BAND_OF_RATE[rate])
        table[key], valA_detail[cond] = {}, {}
        for m, model in models.items():
            p = model.score(Xc)
            thr, f1 = best_threshold(d.y_valA, p)
            thr_clean = table["clean"][m]["threshold"] if rate else thr
            f1_at_clean_thr = f1_score(d.y_valA, (p >= thr_clean).astype(int), average="macro",
                                       zero_division=0)
            table[key][m] = {"f1": round(f1, 4), "threshold": round(thr, 6),
                             "threshold_clean": round(thr_clean, 6), "e": eff[m]}
            valA_detail[cond][m] = {"macro_f1_band_threshold": round(f1, 4),
                                    "macro_f1_clean_threshold": round(float(f1_at_clean_thr), 4),
                                    "pr_auc": round(float(average_precision_score(d.y_valA, p)), 4)}
    for key in table:                       # R = retained F1 relative to the clean condition
        for m in table[key]:
            table[key][m]["r"] = round(table[key][m]["f1"] / table["clean"][m]["f1"], 4)
    print("val-A macro F1:", {k: {m: v["f1"] for m, v in t.items()} for k, t in table.items()}, flush=True)

    # ---------------------------------------------------------------- 4. band edges
    calib = {}
    for kind in C.KINDS:
        calib[kind] = {}
        for rate in C.RATES:
            sigs = []
            for bi, idx in enumerate(batches(len(d.X_valA))):
                Xb = degrade(d.X_valA[idx], kind, rate, seed_for("valA", kind, rate, bi + 1), train_std)
                s = batch_signals(Xb, train_var)
                sigs.append(s["missing_rate"] if kind == "missing" else s["noise_signal"])
            calib[kind][str(rate)] = {"median": round(float(np.median(sigs)), 5),
                                      "min": round(float(np.min(sigs)), 5),
                                      "max": round(float(np.max(sigs)), 5)}
    med = [calib["noise"][str(r)]["median"] for r in C.RATES]
    edges = {"missing": C.MISSING_EDGES,
             "noise": [round((med[i] + med[i + 1]) / 2, 5) for i in range(3)]}
    print("band edges:", edges, flush=True)

    # ---------------------------------------------------------------- 5. weights on val-B
    valB_scores, valB_X = {}, {}
    for kind, rate in C.conditions():
        cond = C.condition_name(kind, rate)
        valB_X[cond] = degrade(d.X_valB, kind, rate, seed_for("valB", kind, rate), train_std)
        valB_scores[cond] = {m: model.score(valB_X[cond]) for m, model in models.items()}
    probe = AdaptiveController(models, table, (1, 0, 0), edges, train_var)
    valB_states = {c: [probe.analyze(batch_signals(X[idx], train_var)) for idx in batches(len(X))]
                   for c, X in valB_X.items()}

    def valB_objective(w):
        ctrl = AdaptiveController(models, table, w, edges, train_var)
        f1s = []
        for cond, states in valB_states.items():
            pred = np.zeros(len(d.y_valB), int)
            for idx, (kind, band) in zip(batches(len(d.y_valB)), states):
                _, m, thr, _ = ctrl.plan(kind, band)
                pred[idx] = (valB_scores[cond][m][idx] >= thr).astype(int)
            f1s.append(f1_score(d.y_valB, pred, average="macro", zero_division=0))
        return float(np.mean(f1s)), {s: ctrl.plan(*s.split(":"))[1] if s != "clean" else
                                     ctrl.plan("clean", "clean")[1] for s in table}

    steps = int(round(1 / C.WEIGHT_STEP))
    grid = []
    for i, j in itertools.product(range(steps + 1), repeat=2):
        if i + j <= steps:
            w = (round(i * C.WEIGHT_STEP, 1), round(j * C.WEIGHT_STEP, 1),
                 round((steps - i - j) * C.WEIGHT_STEP, 1))
            obj, sel = valB_objective(w)
            grid.append({"a": w[0], "b": w[1], "c": w[2], "valB_mean_macro_f1": round(obj, 4),
                         "selection": sel})
    best = max(grid, key=lambda g: (g["valB_mean_macro_f1"], g["a"], g["b"]))
    near_best = [g for g in grid if best["valB_mean_macro_f1"] - g["valB_mean_macro_f1"] <= 0.001]
    weights = (best["a"], best["b"], best["c"])
    print("weights:", weights, "val-B objective:", best["valB_mean_macro_f1"], flush=True)
    print("selection map:", best["selection"], flush=True)

    # static baseline = the single best model on clean val-A (adaptation disabled)
    static = max(C.POOL, key=lambda m: table["clean"][m]["f1"])
    print("static model:", static, flush=True)

    # ---------------------------------------------------------------- 6. TEST (labels once)
    y = d.test_labels()

    def fixed_policy(m, X):
        """A fixed model, timed on the SAME batches the controller sees (fair latency)."""
        p, ms = np.zeros(len(X)), 0.0
        for idx in batches(len(X)):
            t0 = time.perf_counter()
            p[idx] = models[m].score(X[idx])
            ms += 1000 * (time.perf_counter() - t0)
        pred = (p >= table["clean"][m]["threshold"]).astype(int)
        return pred, p, ms

    sweep, improve = {}, {}
    for kind, rate in C.conditions():
        cond = C.condition_name(kind, rate)
        Xc = degrade(d.X_test, kind, rate, seed_for("test", kind, rate), train_std)
        res = {"majority_baseline": metrics(y, np.zeros(len(y), int), np.zeros(len(y)))}
        for m in C.POOL:
            pred, p, ms = fixed_policy(m, Xc)
            res[f"fixed_{m}"] = {**metrics(y, pred, p), "ms_per_1000": round(ms / len(y) * 1000, 2)}
        for name, adapt_thr in (("adaptive", True), ("adaptive_model_only", False)):
            ctrl = AdaptiveController(models, table, weights, edges, train_var, adapt_threshold=adapt_thr)
            pred, p, infos = run_controller(ctrl, Xc)
            ms = sum(i["controller_ms"] + i["inference_ms"] for i in infos)
            res[name] = {**metrics(y, pred, p), "ms_per_1000": round(ms / len(y) * 1000, 2),
                         "models_used": sorted({i["model"] for i in infos}),
                         "states_seen": sorted({i["state"] for i in infos})}
        res["static_baseline"] = {**res[f"fixed_{static}"], "model": static}
        res["new_method_alone"] = res[f"fixed_{C.NEW_METHOD}"]
        sweep[cond] = res
        print(f"test {cond}: static {res['static_baseline']['macro_f1']} | "
              f"nn {res['new_method_alone']['macro_f1']} | adaptive {res['adaptive']['macro_f1']}",
              flush=True)

    clean = sweep["clean"]
    for cond, res in sweep.items():
        s, a = res["static_baseline"], res["adaptive"]
        imp = {"abs_f1_improvement_pp": round(100 * (a["macro_f1"] - s["macro_f1"]), 2),
               "rel_f1_improvement_pct": round(100 * (a["macro_f1"] - s["macro_f1"]) / s["macro_f1"], 2),
               "missed_defect_reduction_pct": round(100 * (s["fn"] - a["fn"]) / s["fn"], 2) if s["fn"] else None,
               "latency_reduction_pct": round(100 * (s["ms_per_1000"] - a["ms_per_1000"]) / s["ms_per_1000"], 2),
               "fn_static": s["fn"], "fn_adaptive": a["fn"]}
        loss = clean["static_baseline"]["macro_f1"] - s["macro_f1"]
        imp["static_f1_loss_pp"] = round(100 * loss, 2)
        if cond != "clean" and loss > 0:
            imp["recovery_pct"] = round(100 * (a["macro_f1"] - s["macro_f1"]) / loss, 1)
        else:
            imp["recovery_pct"] = None   # defined only when degradation caused a positive loss
        improve[cond] = imp

    # acceptance replay: clean x3 -> 10% degraded x3 -> clean x3, identical batches for all policies
    perm = np.random.default_rng(C.SEED).permutation(len(y))
    blocks = np.array_split(perm, 9)
    replay, events_all = {}, []
    for kind in C.KINDS:
        plan = [("clean", 0.0)] * 3 + [(kind, 0.10)] * 3 + [("clean", 0.0)] * 3
        ctrls = {"static_baseline": AdaptiveController(models, table, weights, edges, train_var,
                                                       enabled=False, fixed_model=static),
                 "new_method_alone": AdaptiveController(models, table, weights, edges, train_var,
                                                        enabled=False, fixed_model=C.NEW_METHOD),
                 "adaptive": AdaptiveController(models, table, weights, edges, train_var)}
        rows, phase_pred = [], {n: {"clean_before": [], "degraded": [], "clean_after": []} for n in ctrls}
        phase_y = {"clean_before": [], "degraded": [], "clean_after": []}
        for bi, ((k, r), idx) in enumerate(zip(plan, blocks)):
            Xb = degrade(d.X_test[idx], k, r, seed_for("replay", k, r, bi), train_std)
            phase = "clean_before" if bi < 3 else ("degraded" if bi < 6 else "clean_after")
            phase_y[phase].append(y[idx])
            row = {"batch": bi + 1, "condition": C.condition_name(k, r), "phase": phase}
            for name, ctrl in ctrls.items():
                pred, _, info = ctrl.process(Xb, batch_id=bi + 1)
                phase_pred[name][phase].append(pred)
                row[name] = {"macro_f1": round(f1_score(y[idx], pred, average="macro", zero_division=0), 4),
                             "fn": int(((pred == 0) & (y[idx] == 1)).sum()),
                             "model": info["model"], "state": info["state"],
                             "ms": round(info["controller_ms"] + info["inference_ms"], 2)}
                if name == "adaptive":
                    row["signals"] = info["signals"]
            rows.append(row)
        phases = {name: {ph: metrics(np.concatenate(phase_y[ph]), np.concatenate(pp[ph]))
                         for ph in phase_y}
                  for name, pp in phase_pred.items()}
        for ev in ctrls["adaptive"].events:   # post-hoc outcome, computed AFTER the decision
            ev = dict(ev, replay=kind)
            match = next(r_ for r_ in rows if r_["batch"] == ev["batch"])
            ev["outcome"] = dict(ev["outcome"], macro_f1_post_hoc=match["adaptive"]["macro_f1"],
                                 static_macro_f1_same_batch=match["static_baseline"]["macro_f1"])
            events_all.append(ev)
        replay[kind] = {"batches": rows, "phases": phases,
                        "adaptation_count": len(ctrls["adaptive"].events)}
        print(f"replay {kind}: {len(ctrls['adaptive'].events)} adaptation events; degraded phase macro F1 "
              f"static {phases['static_baseline']['degraded']['macro_f1']} adaptive "
              f"{phases['adaptive']['degraded']['macro_f1']}", flush=True)
        ctrls["adaptive"].save_knowledge(out_dir / f"knowledge_replay_{kind}.json", {
            "data_version": json.loads((C.DATA / "data_version.json").read_text()),
            "config": {"seed": C.SEED, "noise_scale": C.NOISE_SCALE, "batch_size": C.BATCH_SIZE,
                       "rates": C.RATES, "pool": C.POOL, "static_model": static}})

    with open(out_dir / "adaptation_log.jsonl", "w") as f:
        for ev in events_all:
            f.write(json.dumps(ev) + "\n")

    # ---------------------------------------------------------------- midterm reference (clean only)
    mid = json.loads(C.MIDTERM_METRICS.read_text())
    midterm = {}
    for k in ("majority_baseline", "codebert_finetune", "frozen_mlp"):
        t = mid[k]["test@tuned"]
        neg_f1 = 2 * t["tn"] / (2 * t["tn"] + t["fn"] + t["fp"]) if t["tn"] else 0.0
        midterm[k] = {"accuracy": round(t["accuracy"], 4), "precision": round(t["precision"], 4),
                      "recall": round(t["recall"], 4), "f1_vulnerable": round(t["f1"], 4),
                      "macro_f1": round((t["f1"] + neg_f1) / 2, 4), "pr_auc": round(t["pr_auc"], 4),
                      "fn": t["fn"], "tp": t["tp"], "fp": t["fp"], "tn": t["tn"]}

    out = {
        "run": {"smoke": args.smoke, "seconds": round(time.time() - t_start, 1),
                "hardware": f"{platform.machine()} CPU, {__import__('os').cpu_count()} threads",
                "seed": C.SEED, "noise_scale": C.NOISE_SCALE, "batch_size": C.BATCH_SIZE,
                "rates": C.RATES, "test_labels_read": d.test_labels_used},
        "data": {"partitions": d.summary(), "train_rows_removed_leak": d.removed_train_leak},
        "models": {k: {"name": C.MODEL_NAMES[k], "fit_seconds": m.fit_seconds,
                       "latency_ms_per_1000": latency[k], "throughput_rows_per_s": throughput[k],
                       "efficiency_log10_throughput": eff[k],
                       **({"nn_history": m.history} if k == "nn" else {})} for k, m in models.items()},
        "valA_table": table, "valA_detail": valA_detail,
        "band_calibration": calib, "band_edges": edges,
        "weights": {"a": weights[0], "b": weights[1], "c": weights[2],
                    "valB_mean_macro_f1": best["valB_mean_macro_f1"],
                    "n_grid": len(grid), "selection_map": best["selection"],
                    "n_within_0.001_of_best": len(near_best),
                    "worst_valB_mean_macro_f1": min(g["valB_mean_macro_f1"] for g in grid)},
        "weight_grid": grid,
        "static_model": static,
        "test_sweep": sweep, "improvement": improve, "replay": replay,
        "adaptation_count_total": len(events_all),
        "midterm_reference_test": midterm,
    }
    (out_dir / "metrics.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(grid).drop(columns="selection").to_csv(out_dir / "weight_grid.csv", index=False)
    print(f"done in {out['run']['seconds']} s -> {out_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
