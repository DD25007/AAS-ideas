"""Phase UB label quality per epoch (CPU), as Phase R's tools/partner_r/labelq.py: T (same-identity image pairs that share a label / all same-identity pairs) and P (purity of the labels of size >= 2, by images) from the per-epoch
label files of every FINISHED run, scope `pool` (the 20,565 pool images without the 596 byte-identical-file images), pooled over datasets and macro over the 13 datasets.
Label files: <run>/labels/epoch<e>_labels_post.npy (the labels the base trained on, un-clustered images as unique singleton labels, order sorted(pool)); PurificationReID: stage_student/labels (stage_teacher/labels when only the teacher
has run); SpCL (our repo): <run>/state_save/epoch<e>_labels_post.npy.
Gate: for every epoch the number of distinct labels of the file equals clusters + un-clustered of the `[ub-labels] epoch e:` line of the run log (SpCL: `Statistics for epoch e: K clusters, U un-clustered`).
Output <UB>/labelq.json = {run_key: {epochs: {e: {pooled, macro_T, macro_P}}, gate_pass}}.   usage: labelq.py [--only key,key]   (run_key = part/base/recipe/mode/s<seed>)"""
import os, sys, re, json, glob, collections
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import jobs as J
ROOT = "/storage/dd25007/AAS-ideas"
z = np.load(f"{ROOT}/tools/fragment_sim/data/pool.npz", allow_pickle=True); pid, dsn = z["pid"], z["dset"]; paths = z["paths"]
S = json.load(open("/bhallukah/dd25007/dupcheck/splits.json")); H = json.load(open("/bhallukah/dd25007/dupcheck/sha256.json"))
tr = sorted(p for p, _ in S["train"]); assert len(tr) == len(pid) == 20565 and all(os.path.basename(a) == os.path.basename(str(b)) for a, b in zip(tr, paths))
cnt = collections.Counter(H[p] for sp in ("train", "gallery", "query") for p, _ in S[sp]); dup = np.array([cnt[H[p]] >= 2 for p in tr]); assert int(dup.sum()) == 596
gt = np.unique(pid, return_inverse=True)[1]; DSN = sorted(set(dsn)); ds = np.array([DSN.index(x) for x in dsn])
RX_UB = re.compile(r"\[ub-labels\] epoch (\d+): mode \w+: (\d+) clusters, (\d+) un-clustered")
RX_SP = re.compile(r"Statistics for epoch (\d+): (\d+) clusters, (\d+) un-clustered")


def c2(n): n = np.asarray(n, np.int64); return n * (n - 1) // 2


def measures(lab, g):
    if len(lab) == 0: return None
    ul, li = np.unique(lab, return_inverse=True); ug, gi = np.unique(g, return_inverse=True)
    sz = np.bincount(li); cell = np.unique(li.astype(np.int64) * len(ug) + gi, return_counts=True); cl = cell[0] // len(ug); cc = cell[1]
    ng = np.bincount(gi); tot_same = c2(ng).sum(); together = c2(cc).sum()
    mx = np.zeros(len(ul), np.int64); np.maximum.at(mx, cl, cc); ns = sz >= 2
    return dict(T=float(together / tot_same) if tot_same else None, P=float(mx[ns].sum() / sz[ns].sum()) if ns.any() else None, K=int(len(ul)), K2=int(ns.sum()), S=int((sz == 1).sum()), n=int(len(lab)))


def scope(lab):
    k = ~dup; res = {"pooled": measures(lab[k], gt[k])}; Ts, Ps = [], []
    for di in range(len(DSN)):
        m = k & (ds == di); r = measures(lab[m], gt[m])
        if r and r["T"] is not None: Ts.append(r["T"])
        if r and r["P"] is not None: Ps.append(r["P"])
    res["macro_T"] = float(np.mean(Ts)); res["macro_P"] = float(np.mean(Ps)); return res


def label_dir(run, base):
    if base == "spcl": return f"{run}/state_save"
    for c in (f"{run}/stage_student/labels", f"{run}/stage_teacher/labels", f"{run}/labels"):
        if glob.glob(f"{c}/epoch0_labels_post.npy"): return c
    return None


def log_counts(run, base):
    rx = RX_SP if base == "spcl" else RX_UB; st = {}
    files = sorted(glob.glob(f"{run}/attempt_*.log") + glob.glob(f"{run}/stage_*/attempt_*.log") + glob.glob(f"{run}/logs/*.txt"))
    for f in files:
        for l in open(f, errors="replace"):
            m = rx.search(l)
            if m: st[int(m.group(1))] = int(m.group(2)) + int(m.group(3))
    return st


def finished_runs():
    for part in ("part1", "part1k", "part2"):
        for d in sorted(glob.glob(f"{J.UB}/{part}/*/*/*/s*")):
            p = d.split("/"); key = "/".join(p[-6:-5] + p[-5:]); base, recipe, mode, s = p[-4], p[-3], p[-2], p[-1]
            if os.path.exists(f"{d}/run.done") and open(f"{d}/run.done").read().strip().startswith("FINISHED"): yield f"{part}/{base}/{recipe}/{mode}/{s}", d, base


def main():
    out_f = f"{J.UB}/labelq.json"; out = json.load(open(out_f)) if os.path.exists(out_f) else {}
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    for key, run, base in finished_runs():
        if only and key not in only: continue
        if key in out and not only: continue
        ld = label_dir(run, base)
        if not ld: continue
        files = glob.glob(f"{ld}/epoch*_labels_post.npy"); E = max(int(re.findall(r"epoch(\d+)_", f)[0]) for f in files) + 1; stat = log_counts(run, base); r = {"epochs": {}, "gate_fail": [], "n_epochs": E}
        for e in range(E):
            lab = np.load(f"{ld}/epoch{e}_labels_post.npy").astype(np.int64); assert len(lab) == 20565
            if e in stat and len(np.unique(lab)) != stat[e]: r["gate_fail"].append(e)
            r["epochs"][e] = scope(lab)
        r["gate_pass"] = (not r["gate_fail"]) and len(stat) >= E; out[key] = r; print(key, "epochs", E, "gate", r["gate_pass"], flush=True)
        json.dump(out, open(out_f, "w"))
    json.dump(out, open(out_f, "w"))


main()
