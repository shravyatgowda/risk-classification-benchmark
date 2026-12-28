import time

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from torch import nn

SEED = 42


def make_rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=SEED)


class MLPNet(nn.Module):
    def __init__(self, d_in, hidden=(64, 32), dropout=0.2):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TorchMLP(BaseEstimator, ClassifierMixin):
    """Scikit-learn style wrapper around a small PyTorch MLP with a class-weighted loss."""

    def __init__(self, epochs=25, lr=2e-3, batch_size=256, weight_decay=1e-4):
        self.epochs, self.lr, self.batch_size, self.weight_decay = epochs, lr, batch_size, weight_decay

    def fit(self, X, y):
        torch.manual_seed(SEED)
        X = torch.tensor(np.asarray(X, dtype=np.float32))
        y_t = torch.tensor(np.asarray(y, dtype=np.float32))
        self.model_ = MLPNet(X.shape[1])
        pos_weight = (y_t == 0).sum() / (y_t == 1).sum().clamp(min=1)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        g = torch.Generator().manual_seed(SEED)
        self.history_ = []
        for _ in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(len(X), generator=g)
            total = 0.0
            for i in range(0, len(X), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model_(X[idx]), y_t[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            self.history_.append(total / len(X))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        self.model_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.model_(torch.tensor(np.asarray(X, dtype=np.float32)))).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def timed(fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t
