"""The model pool. Every model = mean imputer + StandardScaler + classifier, all fitted on TRAIN only.

rf   Random Forest            (sklearn)
svm  SVM with RBF kernel      (sklearn SVC; score = sigmoid of the decision value, a ranking score)
mlp  MLPClassifier            (midterm configuration, retrained on the same features)
nn   PyTorch feed-forward NN  (NEW METHOD of the endterm)

All models expose: fit(X_train, y_train, X_valA, y_valA) and score(X) -> numbers in [0, 1]
(higher = more likely vulnerable). Only the NN uses val-A, for early stopping (validation data).
"""
import time

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

from config import SEED


class TorchNet(nn.Module):
    """768 -> 256 -> 64 -> 1 with ReLU and dropout."""

    def __init__(self, d_in=768, dropout=0.3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(d_in, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


class PoolModel:
    """One member of the pool: preprocessing fitted on train + one classifier."""

    def __init__(self, key: str, smoke: bool = False):
        self.key = key
        self.smoke = smoke
        self.imputer = SimpleImputer(strategy="mean")   # fills NaN with the TRAINING mean
        self.scaler = StandardScaler()                  # training-fitted scaler
        self.clf = None
        self.fit_seconds = None
        self.history = []                               # NN only: (epoch, loss, val-A ROC-AUC)

    def _prep(self, X):
        return self.scaler.transform(self.imputer.transform(X)).astype(np.float32)

    # ------------------------------------------------------------------ training
    def fit(self, X, y, X_val=None, y_val=None):
        t0 = time.time()
        Z = self.scaler.fit_transform(self.imputer.fit_transform(X)).astype(np.float32)
        if self.key == "rf":
            self.clf = RandomForestClassifier(
                n_estimators=50 if self.smoke else 300, min_samples_leaf=2,
                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED).fit(Z, y)
        elif self.key == "svm":
            self.clf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                           cache_size=2000, random_state=SEED).fit(Z, y)
        elif self.key == "mlp":
            # identical to the midterm alternative method (src/train_frozen_mlp.py)
            self.clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, batch_size=64,
                                     learning_rate_init=1e-3, max_iter=20 if self.smoke else 200,
                                     early_stopping=True, validation_fraction=0.1,
                                     n_iter_no_change=10, random_state=SEED).fit(Z, y)
        elif self.key == "nn":
            self._fit_torch(Z, y, self._prep(X_val), y_val)
        else:
            raise ValueError(self.key)
        self.fit_seconds = round(time.time() - t0, 1)
        return self

    def _fit_torch(self, Z, y, Zv, yv, epochs=40, patience=5, batch=256):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        if self.smoke:
            epochs = 3
        net = TorchNet(Z.shape[1])
        # class-weighted loss: one vulnerable example counts as much as (#safe / #vulnerable) safe ones
        pos_weight = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        Xt, yt = torch.from_numpy(Z), torch.from_numpy(y.astype(np.float32))
        gen = torch.Generator().manual_seed(SEED)
        best_auc, best_state, bad = -1.0, None, 0
        for ep in range(1, epochs + 1):
            net.train()
            perm = torch.randperm(len(Xt), generator=gen)
            total = 0.0
            for i in range(0, len(Xt), batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = loss_fn(net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            net.eval()
            with torch.no_grad():
                pv = torch.sigmoid(net(torch.from_numpy(Zv))).numpy()
            auc = roc_auc_score(yv, pv)
            self.history.append({"epoch": ep, "train_loss": round(total / len(Xt), 4),
                                 "valA_roc_auc": round(float(auc), 4)})
            if auc > best_auc:   # checkpoint selection by validation ROC-AUC (as in the midterm)
                best_auc, bad = auc, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        self.clf = net

    # ------------------------------------------------------------------ inference
    def score(self, X):
        Z = self._prep(X)
        if self.key == "nn":
            with torch.no_grad():
                return torch.sigmoid(self.clf(torch.from_numpy(Z))).numpy().astype(np.float64)
        if self.key == "svm":
            return 1.0 / (1.0 + np.exp(-self.clf.decision_function(Z)))
        return self.clf.predict_proba(Z)[:, 1]

    def latency_ms_per_1000(self, X, repeats=7, rows=2000):
        """Median wall time to score 1000 rows (preprocessing included), after one warm-up call."""
        X = X[:rows]
        self.score(X)   # warm-up: thread pools, caches
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            self.score(X)
            times.append(time.perf_counter() - t0)
        return 1000.0 * float(np.median(times)) * (1000 / len(X))
