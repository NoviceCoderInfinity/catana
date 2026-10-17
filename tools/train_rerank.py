"""Copied from the team's other session (experiments/nn_value/train.py); trains the re-ranker value net.
Train a small MLP value net: 614 engine features -> P(mover wins). Saves numpy weights.

    python train.py --data data/f_selfplay_10k.npz --games 10000 --hidden 64 --out agent_10k/weights.npz
"""
import argparse, os, time
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="one or more .npz files, comma-separated")
p.add_argument("--games", type=int, default=None, help="use only the first N games")
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--epochs", type=int, default=4)
p.add_argument("--dropout", type=float, default=0.3)
p.add_argument("--wd", type=float, default=1e-3)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=0, help="init/shuffle seed (ensembles)")
p.add_argument("--bootstrap", action="store_true", help="train on a bootstrap sample of games")
a = p.parse_args()
torch.manual_seed(a.seed)

parts = [np.load(f) for f in a.data.split(",")]
X = np.concatenate([d["X"] for d in parts])
y = np.concatenate([d["y"] for d in parts])
g = np.concatenate([d["game"] for d in parts])
X[np.isinf(X)] = 20.0     # compact.NO_ROUTE: unreachable port
if a.games is not None:
    keep = g < g.min() + a.games
    X, y, g = X[keep], y[keep], g[keep]
# Split by game, not by position: positions from one game are near-duplicates.
cut = np.quantile(np.unique(g), 0.9)
tr, va = g <= cut, g > cut
if a.bootstrap:  # resample training games with replacement (positions of a game stay together)
    games = np.unique(g[tr])
    pick = np.random.default_rng(a.seed).choice(games, len(games), replace=True)
    weight = np.bincount(np.searchsorted(games, pick), minlength=len(games))
    keep = np.zeros(len(g), bool)
    keep[tr] = weight[np.searchsorted(games, g[tr])] > 0
    tr = keep
mu = X[tr].mean(0)
sd = np.maximum(X[tr].std(0), 1e-3)
Xt = torch.from_numpy((X - mu) / sd).float()
yt = torch.from_numpy(y).float()

net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], a.hidden), torch.nn.ReLU(),
                          torch.nn.Dropout(a.dropout),
                          torch.nn.Linear(a.hidden, 1))
opt = torch.optim.Adam(net.parameters(), lr=3e-4, weight_decay=a.wd)
loss_fn = torch.nn.BCEWithLogitsLoss()
idx = np.flatnonzero(tr)


def validate():
    net.eval()
    with torch.no_grad():
        logit = net(Xt[va]).squeeze(1)
        vl = loss_fn(logit, yt[va]).item()
        acc = ((logit > 0).float() == yt[va]).float().mean().item()
    net.train()
    return vl, acc


# The net memorises whole games within an epoch or two, so validate often and keep the best weights.
best = (float("inf"), None, None)
t0 = time.time()
step = 0
for ep in range(a.epochs):
    np.random.default_rng(ep + 1000 * a.seed).shuffle(idx)
    net.train()
    for i in range(0, len(idx), 512):
        b = idx[i:i + 512]
        opt.zero_grad()
        loss_fn(net(Xt[b]).squeeze(1), yt[b]).backward()
        opt.step()
        step += 1
        if step % 100 == 0:
            vl, acc = validate()
            if vl < best[0]:
                best = (vl, acc, {k: v.clone() for k, v in net.state_dict().items()})
    print(f"epoch {ep+1}  val logloss {validate()[0]:.4f}  best {best[0]:.4f} (acc {best[1]:.3f})")
net.load_state_dict(best[2])
net.eval()
train_s = time.time() - t0

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
W1, b1, W2, b2 = (t.detach().numpy() for t in net.parameters())
np.savez(a.out, mu=mu, sd=sd, W1=W1.T.copy(), b1=b1, W2=W2[0].copy(), b2=b2)
print(f"{len(np.unique(g))} games, {tr.sum()} train / {va.sum()} val positions, "
      f"hidden {a.hidden}, train {train_s:.1f} s -> {a.out}")
