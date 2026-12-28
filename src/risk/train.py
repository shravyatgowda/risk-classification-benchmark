"""Benchmark a Random Forest against a PyTorch MLP.  Run: python -m risk.train

Protocol: 60/20/20 stratified split. Decision threshold is tuned on the validation
set (max F1) and the test set is used once. Also reports 5-fold stratified CV
PR-AUC on the train+val data (threshold-free).
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from .data import SEED, load, make_preprocessor, split, xy
from .models import TorchMLP, make_rf, timed

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[int(np.argmax(f1))])


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    train, val, test = split(df)
    proc = ROOT / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(proc / f"{name}.csv", index=False)
    prep = make_preprocessor(train).fit(xy(train)[0])
    Xtr, ytr = prep.transform(xy(train)[0]), xy(train)[1]
    Xva, yva = prep.transform(xy(val)[0]), xy(val)[1]
    Xte, yte = prep.transform(xy(test)[0]), xy(test)[1]
    models = {"RandomForest (scikit-learn)": make_rf, "MLP (PyTorch)": TorchMLP}

    rows, curves, cms = [], {}, {}
    for name, factory in models.items():
        model = factory()
        _, fit_s = timed(model.fit, Xtr, ytr)
        pva = model.predict_proba(Xva)[:, 1]
        thr = best_threshold(yva, pva)
        pte, inf_s = timed(lambda: model.predict_proba(Xte)[:, 1])
        pred = (pte >= thr).astype(int)

        # 5-fold CV PR-AUC on train+val
        Xall = np.vstack([Xtr, Xva]); yall = np.concatenate([ytr, yva])
        cv = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xall, yall):
            m = factory().fit(Xall[tr], yall[tr])
            cv.append(average_precision_score(yall[te], m.predict_proba(Xall[te])[:, 1]))

        rows.append({
            "model": name, "threshold": round(thr, 3),
            "test_f1": round(f1_score(yte, pred), 4),
            "test_precision": round(precision_score(yte, pred), 4),
            "test_recall": round(recall_score(yte, pred), 4),
            "test_roc_auc": round(roc_auc_score(yte, pte), 4),
            "test_pr_auc": round(average_precision_score(yte, pte), 4),
            "cv_pr_auc_mean": round(float(np.mean(cv)), 4), "cv_pr_auc_std": round(float(np.std(cv)), 4),
            "train_seconds": round(fit_s, 2),
            "inference_ms_per_1000_rows": round(inf_s / len(Xte) * 1000 * 1000, 3),
        })
        p, r, _ = precision_recall_curve(yte, pte)
        curves[name] = (r, p)
        cms[name] = confusion_matrix(yte, pred)
        print(rows[-1])

        if name.startswith("RandomForest"):
            names = prep.get_feature_names_out()
            imp = pd.Series(model.feature_importances_, index=[n.split("__")[1] for n in names]).sort_values(ascending=False)
            imp.round(4).to_csv(OUT / "rf_feature_importance.csv", header=["importance"])

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "model_comparison.csv", index=False)
    meta = {"rows": len(df), "default_rate": round(float(df["default"].mean()), 4),
            "split": {"train": len(train), "val": len(val), "test": len(test)},
            "note": "Synthetic dataset; metrics measured by this script."}
    (OUT / "metrics.json").write_text(json.dumps({"dataset": meta, "results": rows}, indent=2))

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for n, (r, p) in curves.items():
        ax.plot(r, p, label=n)
    ax.axhline(df["default"].mean(), ls="--", c="grey", lw=0.8, label="no-skill")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall (test set)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "precision_recall_curves.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for ax, (n, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center")
        ax.set_title(n.split(" ")[0], fontsize=9); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrices.png", dpi=150)


if __name__ == "__main__":
    main()
