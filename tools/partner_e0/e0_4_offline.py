"""E0.4 offline parts (CPU): (a) redundancy of ConSam's pairs per cycle, exact w.r.t. earlier-cycle answers (and a proxy with the labels saved 10 epochs earlier);
(b) effective merges per ConSam question: units removed by each cycle's answers, measured on the D1 epoch-50 state with C0's constraints cut at cycle boundaries;
(c) same-rate in batches of 250 for the simulated orders (B, R_DINO, ORACLE, as-implemented) on the D1 states -- a PROXY: the true order of the in-run merge answers is not in the logs.
Output /bhallukah/dd25007/phaseE0/out/e0_4_offline.json.  usage: e0_4_offline.py [part ...]  (default: a b c)"""
import sys, os, json, glob, re, collections, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from e0lib import *
import spcl.utils.constrained_clustering as _cc
from spcl.utils.constrained_clustering import constrained_clustering
from common import final_labels
def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
parts = sys.argv[1:] or ["a", "b", "c"]
OUTF = f"{E0}/out/e0_4_offline_{''.join(parts)}.json"
res = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
C0A = "/bhallukah/dd25007/archive/idea-1/runs/C0_consam_det"
RUNDIR = {"M_B": "/bhallukah/dd25007/phaseD3/runs/M_B/s{s}", "M_DINO": "/bhallukah/dd25007/phaseD3/runs/M_DINO/s{s}", "C_cut": "/bhallukah/dd25007/phaseD4/runs/C_cut/s{s}"}
EPOCHS = (0, 10, 20, 30, 40)
N = 20565

def resume_path(arm, s, e):
    if arm == "C0": return f"{C0A}/logs/resume_epoch{e}.pth" if s == 0 else f"{C0A}/s{s}/logs/resume_epoch{e}.pth"
    return RUNDIR[arm].format(s=s) + f"/logs/resume_epoch{e}.pth"

# records (pre-/post-merge) per epoch, via the log parser of e0_4_logs
sys.argv = [sys.argv[0]]
import io, contextlib
src = open("/storage/dd25007/AAS-ideas/tools/partner_e0/e0_4_logs.py").read().split("out = {")[0]
ns = {}; exec(compile(src, "e0_4_logs_head", "exec"), ns); parse = ns["parse"]

if "a" in parts:
    red = {}
    for arm in ("C0", "C_cut", "M_B", "M_DINO"):
        for s in range(4):
            pre, post, cap, merge, stat = parse(arm, s)
            st40 = torch.load(resume_path(arm, s, 40), map_location="cpu", weights_only=False)
            ml = [tuple(map(int, p)) for p in st40["ml_pairs"]]; cl = [tuple(map(int, p)) for p in st40["cl_pairs"]]
            assert len(ml) == (post.get(40) or pre[40])["ml_total"] and len(cl) == (post.get(40) or pre[40])["cl_total"], (arm, s)
            uf = MO._UF(N); blocks = collections.defaultdict(set); rows = []
            prev_ml = prev_cl = 0
            labs = {e: torch.load(resume_path(arm, s, e), map_location="cpu", weights_only=False)["memory_labels"].numpy() for e in (10, 20, 30)}
            for e in EPOCHS:
                r = pre[e]; q = post.get(e, r)
                ml_c, cl_c = ml[prev_ml:r["ml_total"]], cl[prev_cl:r["cl_total"]]                     # ConSam's pairs of this cycle
                ml_red = sum(1 for a, b in ml_c if a != b and uf.find(a) == uf.find(b)); ml_self = sum(1 for a, b in ml_c if a == b)
                cl_red = cl_conf = 0
                for a, b in cl_c:
                    ra, rb = uf.find(a), uf.find(b)
                    if ra == rb: cl_conf += 1
                    elif rb in blocks[ra]: cl_red += 1
                row = dict(epoch=e, ml=len(ml_c), cl=len(cl_c), ml_implied_same=ml_red, cl_implied_different=cl_red, cl_same_component=cl_conf, ml_selfpairs=ml_self)
                if e >= 20:
                    lab = labs[e - 10]; row["proxy_ml_same_label_10_epochs_earlier"] = int(sum(1 for a, b in ml_c if lab[a] == lab[b])); row["proxy_cl_same_label_10_epochs_earlier"] = int(sum(1 for a, b in cl_c if lab[a] == lab[b]))
                rows.append(row)
                for a, b in ml[prev_ml:q["ml_total"]]:                                                     # ConSam + merge answers of this cycle enter the state
                    if a != b:
                        ra, rb = uf.find(a), uf.find(b)
                        if ra != rb: uf.p[rb] = ra
                for a, b in cl[prev_cl:q["cl_total"]]:
                    ra, rb = uf.find(a), uf.find(b)
                    if ra != rb: blocks[ra].add(rb); blocks[rb].add(ra)
                prev_ml, prev_cl = q["ml_total"], q["cl_total"]
            red.setdefault(arm, {})[s] = rows
            print("redundancy", arm, s, [(r["epoch"], r["ml_implied_same"], r["cl_implied_different"]) for r in rows], flush=True)
    res["redundancy"] = red; json.dump(res, open(OUTF, "w"), indent=1)

if "b" in parts:
    eff = {}
    for s in range(4):
        st = load_state(s, with_rerank=False)
        D = np.load(f"{E0}/rerank_s{s}.npy")
        pre, post, cap, merge, stat = parse("C0", s)
        c0 = torch.load(resume_path("C0", s, 10), map_location="cpu", weights_only=False); thr = c0["indep_thres"]
        z = np.load(f"/bhallukah/dd25007/phaseA/constraints/C0_s{s}_e40.npz"); ml = [tuple(map(int, p)) for p in z["ml"]]; cl = [tuple(map(int, p)) for p in z["cl"]]
        post_full, extra = final_labels(None, ml, cl, indep_thres=thr, rerank_dist=D, return_all=True)
        from sklearn.metrics import adjusted_rand_score
        ari = adjusted_rand_score(post_full, st["P"]); same_lab = float((post_full == st["P"]).mean())
        print(f"seed {s}: mirror vs D1's saved P: labels equal {same_lab:.5f}, ARI {ari:.5f}, units {len(np.unique(post_full))} vs {len(np.unique(st['P']))} (the rerank matrix was recomputed on another card: GPU float differences move a few borderline points)", flush=True)
        assert ari > 0.99 and len(np.unique(post_full)) == len(np.unique(st["P"])), f"seed {s}: mirror differs from saved P"
        pre_np3 = extra["pre"]
        cum_ml = [pre[e]["ml_total"] for e in EPOCHS]; cum_cl = [pre[e]["cl_total"] for e in EPOCHS]
        prev = pre_np3.copy(); units = [len(np.unique(prev))]; rows = []
        for k, e in enumerate(EPOCHS):
            lab = constrained_clustering(pre_np3.copy(), D, "~DBSCAN", min_samples=4, ml_pairs=ml[:cum_ml[k]], cl_pairs=cl[:cum_cl[k]])
            units.append(len(np.unique(lab)))
            n_ml = cum_ml[k] - (cum_ml[k - 1] if k else 0); n_cl = cum_cl[k] - (cum_cl[k - 1] if k else 0)
            ux, uy = len(np.unique(prev)), len(np.unique(lab))
            J = len(np.unique(np.stack([np.unique(prev, return_inverse=True)[1], np.unique(lab, return_inverse=True)[1]], 1), axis=0))
            splits, merges = J - ux, J - uy                      # extra pieces of before-units / extra before-pieces joined in after-units; units_after - units_before = splits - merges
            rows.append(dict(cycle=k, epoch=e, questions=n_ml + n_cl, ml=n_ml, cl=n_cl, units_before=ux, units_after=uy, units_removed=ux - uy, splits=int(splits), merges=int(merges),
                             per_question=(ux - uy) / (n_ml + n_cl), per_ml_answer=(ux - uy) / n_ml, merges_per_question=merges / (n_ml + n_cl), splits_per_question=splits / (n_ml + n_cl)))
            prev = lab
        eff[s] = dict(units_without_constraints=units[0], rows=rows)
        print("effective merges (C0 prefixes, seed", s, ")", [(r["epoch"], r["questions"], r["units_removed"], r["merges"], r["splits"]) for r in rows], flush=True)
    res["consam_effect_offline"] = eff; json.dump(res, open(OUTF, "w"), indent=1)

if "c" in parts:
    bat = {}
    for s in range(4):
        st = load_state(s)
        for name, mode in (("B", "centroid20"), ("R_DINO", "dino20"), ("ORACLE", "oracle20")):
            order = [(A, B, (min(A, B), max(A, B))) for A, B, _ in static_order(st, mode)]
            Lp = DynLoop(st); Lp.run(order, qmax=5000)
            same = np.array([x[2] for x in Lp.answers], float)
            bat.setdefault(name, {})[s] = [float(same[i:i + 250].mean()) for i in range(0, 5000, 250)]
        print("batches seed", s, flush=True)
    res["batch_same_rate_simulated"] = bat; json.dump(res, open(OUTF, "w"), indent=1)
print("done")
