"""Question simulation for CR2 / CR3 (and the CR1 descriptive run): a copy of klib.KState.run_arm with more orderings and the candidate set injectable.
arm 'control' = P order, 'sw' = P*|A|*|B| of the closure components (K1-SW), 'cr2' = sw / M_d (post hoc), 'cr3' = static two-model disagreement.  Must reproduce klib's control and sw (checked in cr23.py)."""
import sys
sys.path.insert(0, "/storage/dd25007/AAS-ideas-cr/tools/partner_cr")
import crlib as C
from crlib import KL, MF, np
from threadpoolctl import threadpool_limits


def run(S, arm="control", q_max=1250, pairs=None, X=None, sp_pair=None):
    P = S.P; gt = P["gt"]; pairs = S.pairs if pairs is None else pairs; X = S.X if X is None else X; sp_pair = S.sp_pair if sp_pair is None else sp_pair
    model = MF.Fuse(S.sp_list, "full"); hist = S.hist
    Q = MF.Questioner(S.g, P["N"], S.ml_b, S.cl_b, gt)
    npair = len(pairs); asked = np.zeros(npair, bool); dead = np.zeros(npair, bool); scores = np.full(npair, np.nan)
    cur_ids, cur_y, cur_sp = [], [], []; answers, qlog, fits = [], [], []; EVERY = MF.EVERY
    A, B = pairs[:, 0], pairs[:, 1]; st = dict(csz=None, roots=None, last=-1, Md=None)
    if arm == "cr3":
        da = S.udom[A]; mx = np.maximum(X[:, 0], X[:, 1]); keep = np.zeros(npair, bool)
        for d in np.unique(da):
            m = da == d; keep[m] = mx[m] >= np.percentile(mx[m], 50)
        prio3 = np.where(keep, np.abs(X[:, 0] - X[:, 1]), -np.inf)

    def replan():
        Xa = np.vstack([hist.X, X[cur_ids]]) if cur_ids else hist.X
        sa = np.concatenate([hist.sp, np.asarray(cur_sp, dtype="<U32")]) if cur_ids else hist.sp
        ya = np.concatenate([hist.y, np.asarray(cur_y, int)]) if cur_ids else hist.y
        with threadpool_limits(limits=1):
            info = model.fit(Xa, sa, ya); info["n_this_cycle"] = len(cur_y); fits.append(info)
            rem = np.where(~asked)[0]; scores[rem] = model.scores(X[rem], sp_pair[rem])

    def components():
        if st["last"] == Q.n + Q.free: return
        st["last"] = Q.n + Q.free; st["roots"] = np.array([Q.cuf.find(u) for u in range(S.U)]); st["csz"] = np.bincount(st["roots"], weights=S.size, minlength=S.U)

    if arm != "cr3":
        replan()
        if arm == "cr2":                       # M_d from the round-start fit (addendum 1 item 15): sum over the dataset's candidate pairs of P0*|A|*|B|, round-start unit sizes
            w0 = scores * S.size[A] * S.size[B]; da = S.udom[A]; st["Md"] = np.bincount(da, weights=w0, minlength=S.n_ds)[da]
    while len(answers) < q_max:
        if arm == "control": eff = scores
        elif arm == "cr3": eff = prio3
        else:
            components(); w = st["csz"][st["roots"][A]] * st["csz"][st["roots"][B]]; eff = scores * w
            if arm == "cr2": eff = eff / st["Md"]
        eff = np.where(asked | dead, -np.inf, eff)
        pi = int(np.argmax(eff))
        if not np.isfinite(eff[pi]): break
        r = Q.step(int(A[pi]), int(B[pi]))
        if r is None:
            dead[pi] = True; continue
        a, b, same = r
        qlog.append(dict(unit_a=int(A[pi]), unit_b=int(B[pi]), img_a=a, img_b=b, p=float(scores[pi]), answer=bool(same), dataset=int(S.udom[A[pi]]), cand=pi))
        answers.append((a, b, same)); asked[pi] = True; cur_ids.append(pi); cur_y.append(int(same)); cur_sp.append(sp_pair[pi])
        if arm != "cr3" and len(answers) % EVERY == 0 and len(answers) < q_max: replan()
    comp = np.array([Q.cuf.find(u) for u in range(S.U)])
    return dict(answers=answers, qlog=qlog, comp=comp, fits=fits, Q=Q, asked=asked, dead=dead)
