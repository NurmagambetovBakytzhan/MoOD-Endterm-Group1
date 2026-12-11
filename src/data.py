"""Data access for the endterm.

1. `export` (run once): copies the midterm's frozen CodeBERT embeddings and split/label metadata
   from the midterm warehouse into ENDTERM MoOD/data/. The midterm files are only read.
2. `load`: returns train / val-A / val-B / test. The test labels are kept apart and are
   only given out by `test_labels()`, which the experiment calls once, at the end.
3. `quality_checks`: duplicate and leakage checks across the partitions.

    python src/data.py --export
"""
import argparse
import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (DATA, MIDTERM_EMB, MIDTERM_WAREHOUSE, RESULTS, SEED, SPLITS,
                    VAL_A_FRACTION)


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export():
    """Midterm warehouse + embeddings -> data/X_<split>.npy and data/meta.csv."""
    DATA.mkdir(exist_ok=True)
    con = sqlite3.connect(MIDTERM_WAREHOUSE)
    # Same query and ORDER BY as the midterm loader (src/etl.py:load_split), so row i of the
    # metadata belongs to row i of the cached embedding matrix.
    q = """SELECT f.function_id, s.split, l.is_vulnerable AS label, f.part, f.code_hash, f.cwe,
                  f.n_tokens
           FROM java_function f
           JOIN vulnerability_label l ON l.function_id = f.function_id
           JOIN data_split s ON s.function_id = f.function_id
           WHERE s.split = ? AND s.is_active = 1
           ORDER BY f.function_id"""
    metas = []
    for s in SPLITS:
        df = pd.read_sql_query(q, con, params=(s,))
        X = np.load(MIDTERM_EMB / f"frozen_mlp_{s}_512.npy").astype(np.float32)
        assert len(df) == len(X), f"{s}: {len(df)} metadata rows but {len(X)} embeddings"
        np.save(DATA / f"X_{s}.npy", X)
        metas.append(df)
    src = con.execute("SELECT name, url, version, licence, sha256 FROM source_dataset").fetchone()
    con.close()

    meta = pd.concat(metas, ignore_index=True)
    # Cross-check the order against the midterm's stored predictions (same function ids, same labels)
    mid_pred = pd.read_csv(MIDTERM_EMB.parent / "predictions_frozen_mlp.csv")
    for s in ("val", "test"):
        a = meta[meta.split == s][["function_id", "label"]].reset_index(drop=True)
        b = mid_pred[mid_pred.split == s][["function_id", "label"]].reset_index(drop=True)
        assert a.equals(b), f"order of {s} differs from the midterm predictions"
    meta.to_csv(DATA / "meta.csv", index=False)

    version = {
        "dataset": dict(zip(["name", "url", "version", "licence", "archive_sha256"], src)),
        "features": "frozen microsoft/codebert-base, mean of last hidden layer, max 512 tokens "
                    "(midterm src/train_frozen_mlp.py)",
        "feature_files_sha256": {s: sha256_of(DATA / f"X_{s}.npy") for s in SPLITS},
        "meta_sha256": sha256_of(DATA / "meta.csv"),
    }
    (DATA / "data_version.json").write_text(json.dumps(version, indent=2))
    print("exported:", {s: int((meta.split == s).sum()) for s in SPLITS})


def row_hash(row: np.ndarray) -> str:
    """Fingerprint of one feature row (identical rows -> identical hash)."""
    return hashlib.md5(row.tobytes()).hexdigest()


class Splits:
    """Feature matrices and labels. Test labels are private: use test_labels() once."""

    def __init__(self):
        meta = pd.read_csv(DATA / "meta.csv")
        X = {s: np.load(DATA / f"X_{s}.npy") for s in SPLITS}
        m = {s: meta[meta.split == s].reset_index(drop=True) for s in SPLITS}

        # Feature-level leakage: functions longer than 512 tokens are truncated, so different code
        # can give the SAME embedding row. Train rows identical to a val/test row are removed from
        # train only (val and test stay as in the original split).
        eval_rows = {row_hash(r) for s in ("val", "test") for r in X[s]}
        keep = np.array([row_hash(r) not in eval_rows for r in X["train"]])
        self.removed_train_leak = int((~keep).sum())
        m["train"] = m["train"][keep].reset_index(drop=True)
        self.X_train, self.y_train = X["train"][keep], m["train"].label.to_numpy()
        # val -> val-A / val-B, stratified so both halves keep the 1:38 class ratio
        idx = np.arange(len(m["val"]))
        ia, ib = train_test_split(idx, train_size=VAL_A_FRACTION, stratify=m["val"].label,
                                  random_state=SEED)
        ia, ib = np.sort(ia), np.sort(ib)
        self.X_valA, self.y_valA = X["val"][ia], m["val"].label.to_numpy()[ia]
        self.X_valB, self.y_valB = X["val"][ib], m["val"].label.to_numpy()[ib]
        self.X_test = X["test"]
        self.meta = {"train": m["train"], "valA": m["val"].iloc[ia].reset_index(drop=True),
                     "valB": m["val"].iloc[ib].reset_index(drop=True), "test": m["test"]}
        self._y_test = m["test"].label.to_numpy()
        self.test_labels_used = 0

    def test_labels(self):
        """Final evaluation only. The counter lets tests verify it is called once."""
        self.test_labels_used += 1
        return self._y_test

    def summary(self):
        out = {}
        for name, y in (("train", self.y_train), ("valA", self.y_valA), ("valB", self.y_valB),
                        ("test", self._y_test)):
            out[name] = {"n": int(len(y)), "n_vulnerable": int(y.sum()),
                         "positive_rate": round(float(y.mean()), 4)}
        return out


def quality_checks(d: Splits) -> dict:
    """Duplicate / leakage checks between partitions (code hashes and identical feature rows)."""
    parts = {"train": d.X_train, "valA": d.X_valA, "valB": d.X_valB, "test": d.X_test}
    hashes = {k: set(d.meta[k].code_hash) for k in parts}
    rowh = {k: {row_hash(r) for r in v} for k, v in parts.items()}
    pairs = [("train", "valA"), ("train", "valB"), ("train", "test"), ("valA", "valB"),
             ("valA", "test"), ("valB", "test")]
    res = {"code_hash_overlap": {f"{a}-{b}": len(hashes[a] & hashes[b]) for a, b in pairs},
           "feature_row_overlap": {f"{a}-{b}": len(rowh[a] & rowh[b]) for a, b in pairs},
           "duplicate_code_within_train": int(d.meta["train"].code_hash.duplicated().sum()),
           "train_rows_removed_identical_embedding_to_val_or_test": d.removed_train_leak,
           "duplicate_feature_rows_within_train_kept": int(
               pd.Series([row_hash(r) for r in d.X_train]).duplicated().sum()),
           "note": "identical embeddings come from functions longer than 512 tokens that share "
                   "their first 512 tokens (often a vulnerable/fixed P1/P2 pair); the "
                   "feature_row_overlap counts are measured AFTER the train-only removal",
           "nan_in_clean_features": int(sum(np.isnan(v).sum() for v in parts.values())),
           "n_features": int(d.X_train.shape[1]),
           "target_leakage": "features are only CodeBERT embeddings of the code text; label, "
                             "CWE, commit and part columns are never used as predictors",
           "partitions": d.summary()}
    # strongest single-feature correlation with the label on train (a cheap target-leak alarm)
    Xc = d.X_train - d.X_train.mean(0)
    yc = d.y_train - d.y_train.mean()
    corr = (Xc * yc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12)
    res["max_abs_feature_label_corr_train"] = round(float(np.abs(corr).max()), 4)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    if args.export:
        export()
    d = Splits()
    q = quality_checks(d)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "data_quality.json").write_text(json.dumps(q, indent=2))
    print(json.dumps(q, indent=2))
