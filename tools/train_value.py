"""Fit P(win | observable features) on data from tools/gen_data.py; export for numpy inference.

    python tools/train_value.py --data data/v1 --out core/value_v1.npz

Split by game (not by position) so validation positions come from games never seen in training.
Fits logistic regression and a small MLP, reports validation log-loss / accuracy / AUC for both,
and exports the chosen one as plain arrays (mean, scale, W1, b1, W2, b2 or w, b).
"""
import argparse
import glob
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
from features import NAMES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--pick", default="best", choices=["best", "linear", "mlp"])
    args = ap.parse_args()
    Xs, ys, gs = [], [], []
    files = [f for d in args.data for f in sorted(glob.glob(os.path.join(ROOT, d, "*.npz")))]
    for k, f in enumerate(files):  # game ids are unique per file; offset them per file
        z = np.load(f)
        Xs.append(z["X"]), ys.append(z["y"]), gs.append(z["g"] + k * 10**9)
    X, y, g = np.concatenate(Xs).astype(np.float64), np.concatenate(ys), np.concatenate(gs)
    games = np.unique(g)
    rng = np.random.default_rng(0)
    val_games = set(rng.choice(games, max(1, len(games) // 10), replace=False).tolist())
    va = np.fromiter((x in val_games for x in g), bool, len(g))
    mean, scale = X[~va].mean(0), X[~va].std(0) + 1e-6
    Z = (X - mean) / scale
    print(f"{len(y)} positions, {len(games)} games, {va.sum()} val positions, base rate {y.mean():.3f}")

    lin = LogisticRegression(C=1.0, max_iter=2000).fit(Z[~va], y[~va])
    mlp = MLPClassifier(hidden_layer_sizes=(args.hidden,), alpha=1e-3, max_iter=60, early_stopping=True,
                        random_state=0).fit(Z[~va], y[~va])
    res = {}
    for name, m in (("linear", lin), ("mlp", mlp)):
        p = m.predict_proba(Z[va])[:, 1]
        res[name] = log_loss(y[va], p)
        print(f"{name:6s} val logloss {res[name]:.4f}  acc {((p > 0.5) == y[va]).mean():.3f}  "
              f"auc {roc_auc_score(y[va], p):.4f}")
    top = np.argsort(-np.abs(lin.coef_[0]))[:15]
    print("linear top weights (standardised):", ", ".join(f"{NAMES[i]} {lin.coef_[0][i]:+.2f}" for i in top))
    pick = min(res, key=res.get) if args.pick == "best" else args.pick
    if pick == "linear":
        np.savez(os.path.join(ROOT, args.out), kind="linear", mean=mean, scale=scale,
                 w=lin.coef_[0], b=lin.intercept_)
    else:
        np.savez(os.path.join(ROOT, args.out), kind="mlp", mean=mean, scale=scale,
                 W1=mlp.coefs_[0], b1=mlp.intercepts_[0], W2=mlp.coefs_[1][:, 0], b2=mlp.intercepts_[1])
    print(f"exported {pick} -> {args.out}")


if __name__ == "__main__":
    main()
