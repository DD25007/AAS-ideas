"""B0: per-seed SD of the M_FU macro mAP and the minimum detectable difference at 80 % power of the exact two-sided permutation test, 4 + 4 (70 splits; min p = 2/70 = 0.0286).
Power by Monte Carlo (fixed seed): arm A ~ N(0, sd), arm B ~ N(delta, sd), sd = ddof-1 SD of the four M_FU per-seed macro mAPs (E1, cre_result.json).  usage: mde.py -> prints and writes json"""
import json, itertools, sys
import numpy as np
d = json.load(open("/bhallukah/dd25007/phaseCRE/cre_result.json"))
m = np.array(d["macro"]["M_FU"]) * 100
sd = float(m.std(ddof=1)); sd_cr2 = float(np.array(d["macro"]["M_CR2"]).std(ddof=1) * 100)
SPL = np.array([c for c in itertools.combinations(range(8), 4)])           # 70 splits: which 4 of the 8 are arm B
def perm_p(a, b):
    x = np.r_[a, b]; obs = abs(b.mean() - a.mean()); n = 0
    for c in SPL:
        mk = np.zeros(8, bool); mk[c] = True; n += abs(x[mk].mean() - x[~mk].mean()) >= obs - 1e-12
    return n / len(SPL)
MASK = np.zeros((70, 8), bool)
for i, c in enumerate(SPL): MASK[i, c] = True
def power(delta, sdv, n=40000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed); x = rng.normal(0, sdv, (n, 8)); x[:, 4:] += delta        # arm A = columns 0..3, arm B = 4..7 (a split in SPL)
    sB = MASK.astype(float) @ x.T / 4                                                              # (70, n) mean of the 'B' group of every split
    sA = (x.sum(1)[None, :] - sB * 4) / 4; diff = np.abs(sB - sA)
    obs = np.abs(x[:, 4:].mean(1) - x[:, :4].mean(1))                                              # observed split
    cnt = (diff >= obs[None, :] - 1e-12).sum(0)
    return float(((cnt / 70) < alpha).mean())
grid = np.arange(0.0, 2.0001, 0.01)
res = {}
for name, s in (("M_FU_sd", sd), ("M_CR2_sd (descriptive: the CR-E arm)", sd_cr2), ("pooled", float(np.sqrt((sd**2 + sd_cr2**2) / 2)))):
    pw = [power(g, s) for g in grid]; mde = next((float(g) for g, p in zip(grid, pw) if p >= 0.8), None)
    res[name] = dict(sd_pp=s, mde_pp=mde, power_at={"0.04": power(0.04, s), "0.25": power(0.25, s), "0.5": power(0.5, s), "1.0": power(1.0, s)}, power_at_mde=power(mde, s) if mde else None)
out = dict(per_seed_macro_pct=m.tolist(), mean=float(m.mean()), sd_ddof1_pp=sd, min_p_exact_two_sided=2 / 70, n_splits=70, method="Monte Carlo 40000 draws per delta, seed 0, grid step 0.01 pp; reject iff exact two-sided permutation p < 0.05 (= the observed split is the most extreme of the 70)",
           results=res, predicted_delta_pp=0.93 * 0.047, mde_exceeds_0p5=bool(res["M_FU_sd"]["mde_pp"] is None or res["M_FU_sd"]["mde_pp"] > 0.5))
json.dump(out, open("/bhallukah/dd25007/phaseV/mde.json", "w"), indent=1); print(json.dumps(out, indent=1))
