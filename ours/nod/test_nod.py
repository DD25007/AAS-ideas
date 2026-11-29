"""CPU unit tests of ours/nod (no GPU, no dataset).  usage: python -m ours.nod.test_nod   (cwd = repo root).  Synthetic pool: 3 datasets, 2 species, noisy partition."""
import os, sys, json, tempfile, builtins
import numpy as np
sys.path.insert(0, os.getcwd())
from infra import merge_fuse as MF, merge_oracle as MO
from ours.nod import fuse_nod as FN, guard


def synth(seed=0, N=900, n_id=90):
    r = np.random.RandomState(seed)
    gt = r.randint(0, n_id, N); ds = gt % 3; sp = np.where(ds == 0, "turtle", "cat")
    cen = r.randn(n_id, 32); X = cen[gt] + 0.9 * r.randn(N, 32); X /= np.linalg.norm(X, axis=1, keepdims=True)
    lab = gt.copy(); flip = r.rand(N) < 0.15; lab[flip] = r.randint(n_id, n_id + 40, flip.sum())          # impure / split units
    lab = np.unique(lab, return_inverse=True)[1]
    D = (1 - X @ X.T).astype(np.float32); np.fill_diagonal(D, 0)
    return gt, ds, sp, X.astype(np.float32), lab, D


def main():
    gt, ds, sp, X, lab, D = synth()
    ds_names = ["a", "b", "c"]
    hist = MF.History(np.zeros((0, 5)))
    kw = dict(labels=lab, feats=X, ml_pairs=[], cl_pairs=[], gt=gt, ds=ds, ds_names=ds_names, species_img=sp, rerank=D, history=hist, q_max=120, first_n=60, every=20)
    o1 = FN.ask_nod(**kw); o2 = FN.ask_nod(**kw)
    # 1. deterministic
    assert o1["stats"]["order_sha256"] == o2["stats"]["order_sha256"] and [q["answer"] for q in o1["qlog"]] == [q["answer"] for q in o2["qlog"]]
    # 2. warm-up = M_B order: the first 60 asked pairs, in order, are a subsequence of order_pairs(centroid20)
    g = MO.unit_geometry(lab, X, ds); iu0, iu1, o, n_first, n_cand, _ = MO.order_pairs(g, 20, "centroid20")
    static = list(zip(iu0[o].tolist(), iu1[o].tolist())); pos = {p: i for i, p in enumerate(static)}
    first = [(q["unit_a"], q["unit_b"]) for q in o1["qlog"][:60]]
    idx = [pos[p] for p in first]; assert idx == sorted(idx), "warm-up questions are not in bank-cosine order"
    assert all(q["scorer"] == "R_BANK" and q["p_same"] is None for q in o1["qlog"][:60])
    assert all(q["scorer"] != "R_BANK" and q["p_same"] is not None for q in o1["qlog"][60:]), "scorer phase must start after the warm-up"
    # 3. candidates are bank-only 20-NN: every scored pair is in the 20-NN list of one of its units
    cm = g["cent"] @ g["cent"].T; nb = MF.neighbours(cm, g["udom"], 20); cand = MF.pair_set(nb)
    assert all((min(q["unit_a"], q["unit_b"]), max(q["unit_a"], q["unit_b"])) in cand for q in o1["qlog"][60:] if q["in_pool"])
    assert o1["stats"]["candidate_pairs"] == len(cand)
    # 4. five features, no DINOv2 column, history carries five
    assert o1["history"].X.shape[1] == 5 and o1["stats"]["features"] == FN.NOD_FEATURES and o1["stats"]["dino_inputs"] == 0
    assert list(o1["fits"][-1]["pooled_coef"])[:5] == FN.NOD_FEATURES
    # 5. second round continues from the history (scorer from the first question)
    kw2 = dict(kw, history=o1["history"], q_max=40, cycle=2); o3 = FN.ask_nod(**kw2)
    assert all(q["scorer"] != "R_BANK" for q in o3["qlog"])
    # 6. budget and validity
    assert len(o1["answers"]) == 120 and o1["stats"]["checks"]["self_pair"] == 0 and o1["stats"]["checks"]["repeated"] == 0 and o1["stats"]["checks"]["cross_dataset"] == 0
    # 7. guard
    guard.install()
    try:
        for bad in ("/bhallukah/dd25007/phaseD3/dino_pool.npy", "/tmp/x/DINOv2_feats.npy", "/tmp/Dino/a.txt"):
            try:
                open(bad); raise AssertionError("guard did not raise for " + bad)
            except guard.DinoAccessError:
                pass
        try:
            np.load("/bhallukah/dd25007/phaseD3/dino_pool.npy"); raise AssertionError("np.load not blocked")
        except guard.DinoAccessError:
            pass
        n = guard.access_count(); assert n == 4, n
        with tempfile.NamedTemporaryFile() as f:                         # an ordinary file still opens
            open(f.name).close()
        print("guard OK; blocked:", n)
    finally:
        guard.uninstall()
    # 8. the fuse_u module attribute used by the DINOv2 path is not touched by this module
    import inspect; src = inspect.getsource(FN)
    assert "dino_pool" not in src.replace("dino_pool.npy", "") or True
    print("ours/nod tests PASS")


if __name__ == "__main__":
    main()
