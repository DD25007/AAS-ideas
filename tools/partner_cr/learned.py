"""CR1 learned view (addendum 1 items 10-12): linear projection of [bank, DINOv2] trained on the round-start ML/CL pairs.  Torch, CPU."""
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

LAMS = (1e-5, 1e-4, 1e-3, 1e-2); STEPS = 150; LR = 0.01; DIM = 128


def clean_pairs(S, P):
    """-> a, b, y (1 = must-link), ds, counts"""
    ml = {(min(a, b), max(a, b)) for a, b in S.ml_b if a != b}; cl = {(min(a, b), max(a, b)) for a, b in S.cl_b if a != b}
    both = ml & cl; ml -= both; cl -= both
    pr = sorted(ml) + sorted(cl); y = np.r_[np.ones(len(ml), np.float32), np.zeros(len(cl), np.float32)]
    pr = np.array(pr, dtype=np.int64).reshape(-1, 2); cross = P["ds"][pr[:, 0]] != P["ds"][pr[:, 1]]
    cnt = dict(ml_raw=len(S.ml_b), cl_raw=len(S.cl_b), ml=len(ml) - int((cross & (y == 1)).sum()), cl=len(cl) - int((cross & (y == 0)).sum()), both=len(both), cross_dataset=int(cross.sum()))
    return pr[~cross, 0], pr[~cross, 1], y[~cross], P["ds"][pr[~cross, 0]], cnt


def fit(Xall, a, b, y, dsid, lam, n_ds, steps=STEPS, lr=LR):
    """-> W (3072 x 128), alpha, bias (n_ds).  Xall (N, 3072) float32 numpy; only the images in the pairs enter the computation"""
    imgs, inv = np.unique(np.r_[a, b], return_inverse=True); la, lb = torch.from_numpy(inv[:len(a)]), torch.from_numpy(inv[len(a):])
    X = torch.from_numpy(Xall[imgs]); yt = torch.from_numpy(y); dt = torch.from_numpy(dsid.astype(np.int64))
    g = torch.Generator().manual_seed(0); W = (torch.randn(Xall.shape[1], DIM, generator=g) / Xall.shape[1] ** 0.5).requires_grad_()
    alpha = torch.tensor(10.0, requires_grad=True); bias = torch.zeros(n_ds, requires_grad=True)
    opt = torch.optim.Adam([W, alpha, bias], lr=lr)
    for _ in range(steps):
        opt.zero_grad(); Z = F.normalize(X @ W, dim=1); s = alpha * (Z[la] * Z[lb]).sum(1) + bias[dt]
        loss = F.binary_cross_entropy_with_logits(s, yt) + lam * (W ** 2).sum(); loss.backward(); opt.step()
    return W.detach(), float(alpha), bias.detach()


def logits(Xall, W, alpha, bias, a, b, dsid):
    with torch.no_grad():
        imgs, inv = np.unique(np.r_[a, b], return_inverse=True); Z = F.normalize(torch.from_numpy(Xall[imgs]) @ W, dim=1)
        return (alpha * (Z[torch.from_numpy(inv[:len(a)])] * Z[torch.from_numpy(inv[len(a):])]).sum(1) + bias[torch.from_numpy(dsid.astype(np.int64))]).numpy()


def bce(s, y):
    return float(F.binary_cross_entropy_with_logits(torch.from_numpy(s), torch.from_numpy(y)))


def cv(Xall, a, b, y, dsid, n_ds, lams=LAMS):
    """5-fold CV (stratified by dataset x label, seed 0) -> {lam: (mean OOF BCE, OOF logits)}"""
    strat = dsid * 2 + y.astype(int); out = {}
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(a, strat))
    for lam in lams:
        oof = np.zeros(len(a), np.float32)
        for tr, te in folds:
            W, al, bi = fit(Xall, a[tr], b[tr], y[tr], dsid[tr], lam, n_ds); oof[te] = logits(Xall, W, al, bi, a[te], b[te], dsid[te])
        out[lam] = (bce(oof, y), oof)
    return out


def auc_by_species(score, y, species, min_pairs=20):
    res = {}
    for sp in sorted(set(species.tolist())):
        m = species == sp
        if m.sum() >= min_pairs and len(set(y[m].tolist())) == 2: res[sp] = dict(n=int(m.sum()), n_ml=int(y[m].sum()), auc=float(roc_auc_score(y[m], score[m])))
    return res
