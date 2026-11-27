#!/usr/bin/env python3
"""Phase UB, Purification gate addendum (reports/phaseUB_addendum_purif_gate.md, 27 Nov 2026): the CPU-only evaluation.
  purif_gate_eval.py status   -> prints the next action for the driver as JSON: {"next": ["nh", i] | ["ho", i] | null, "done": bool, ...}  (null + done = nothing left to run)
  purif_gate_eval.py final    -> writes gates/purif_addendum/result.json and verdict.json (test1, test2) from whatever exists

Test 1: the six epoch-0 probes of the no-hook build (t1_nohook_probe/rep<i>/dbscan_call0.npy): cluster counts, distinct arrays (numpy.array_equal), pairwise number of images whose raw label differs
        and (information) whose cluster membership differs after matching clusters by overlap.  CONFIRMED-BASE-ND iff >= 2 distinct arrays among the probes.
Test 2: pairs (hook-off run h, no-hook run n) with array-equal epoch-0 labels and both with a 50-loss trace; max |h - n| over the 50 losses <= THRESH.  Examination order (fixed here, before any run):
        no-hook runs t2_nohook_1..6 in order; for each, the hook-off candidates in order [existing round-1 off, existing hookoff2 off, new t2_off_1..6]; the FIRST matched pair decides
        (every matched pair is reported).  PASS if that pair is within THRESH, FAIL if it exceeds it, FAIL (no pair) once 6 new hook-off attempts and the no-hook budget (6) are used up."""
import os, sys, json, glob, itertools
import numpy as np
UB = "/bhallukah/dd25007/phaseUB"; G = f"{UB}/gates"; OUT = f"{G}/purif_addendum"
THRESH = 0.0578007698059082            # nohook_spread_3runs of gates/status/G-hook-off_purification.json (A, B, C, all at 928 clusters), fixed by the addendum
NH_MAX = 6; HO_MAX = 6; PROBES = 6
EXISTING_HO = [("existing_round1_off", f"{G}/hookoff/purification/off"), ("existing_hookoff2_off", f"{G}/hookoff2/purification/off")]
OLD_NH = {"A": f"{G}/hookoff2/purification/nohook_a", "B": f"{G}/hookoff2/purification/nohook_b", "C": f"{G}/hookoff2/purification/nohook_c"}


def jl(p):
    try: return json.load(open(p))
    except Exception: return None


def lab(p):
    try: return np.load(p)
    except Exception: return None


def done(d):
    try: return open(f"{d}/run.done").read().strip().startswith("FINISHED")
    except Exception: return False


def trace(d):
    t = jl(f"{d}/stage_teacher/loss_trace.json"); return t if isinstance(t, list) and len(t) == 50 else None


def nh_run(i): d = f"{OUT}/t2_nohook_{i}"; return dict(name=f"t2_nohook_{i}", dir=d, kind="nohook", labels=lab(f"{d}/stage_teacher/probe/dbscan_call0.npy"), trace=trace(d), done=done(d))
def ho_new(i): d = f"{OUT}/t2_off_{i}"; return dict(name=f"t2_off_{i}", dir=d, kind="hookoff_new", labels=lab(f"{d}/stage_teacher/probe/dbscan_call0.npy"), trace=trace(d), done=done(d), hook_labels=lab(f"{d}/stage_teacher/labels/epoch0_labels_in.npy"))
def ho_old(name, d): return dict(name=name, dir=d, kind="hookoff_existing", labels=lab(f"{d}/stage_teacher/labels/epoch0_labels_in.npy"), trace=trace(d), done=True)


def ok_run(r): return r["labels"] is not None and r["trace"] is not None


def membership_diff(a, b):
    """images whose cluster membership differs after matching the clusters of a to those of b by overlap (Hungarian; -1 is a class of its own); information only"""
    from scipy.optimize import linear_sum_assignment
    ua, ia = np.unique(a, return_inverse=True); ub, ib = np.unique(b, return_inverse=True)
    M = np.zeros((len(ua), len(ub)), dtype=np.int64); np.add.at(M, (ia, ib), 1)
    r, c = linear_sum_assignment(-M); return int(len(a) - M[r, c].sum())


def pairs_found():
    """all matched pairs, in the fixed examination order"""
    HO = [ho_old(n, d) for n, d in EXISTING_HO] + [ho_new(i) for i in range(1, HO_MAX + 1)]; out = []
    for i in range(1, NH_MAX + 1):
        n = nh_run(i)
        if not ok_run(n): continue
        for h in HO:
            if ok_run(h) and h["labels"].shape == n["labels"].shape and np.array_equal(h["labels"], n["labels"]):
                d = float(max(abs(x - y) for x, y in zip(h["trace"], n["trace"])))
                out.append(dict(hookoff=h["name"], nohook=n["name"], clusters=int(len(set(n["labels"].tolist()) - {-1})), max_abs_diff=d, within=bool(d <= THRESH), thresh=THRESH))
    return out


def status():
    P = pairs_found()
    nh_done = [i for i in range(1, NH_MAX + 1) if nh_run(i)["done"]]; ho_done = [i for i in range(1, HO_MAX + 1) if ho_new(i)["done"]]
    nxt = None
    if not P:
        # alternate: no-hook 1, hook-off 1, no-hook 2, hook-off 2, ... until a pair exists or both budgets are used
        if len(nh_done) == 0: nxt = ["nh", 1]
        elif len(ho_done) < len(nh_done) and len(ho_done) < HO_MAX: nxt = ["ho", len(ho_done) + 1]
        elif len(nh_done) < NH_MAX: nxt = ["nh", len(nh_done) + 1]
        elif len(ho_done) < HO_MAX: nxt = ["ho", len(ho_done) + 1]
    return dict(next=nxt, done=bool(P) or nxt is None, pairs=P, nh_done=nh_done, ho_done=ho_done)


def test1():
    reps = []
    for i in range(PROBES):
        f = f"{OUT}/t1_nohook_probe/rep{i}"; a = lab(f"{f}/dbscan_call0.npy")
        if a is None: continue
        c = open(f"{f}/card.txt").read().strip() if os.path.exists(f"{f}/card.txt") else None
        reps.append(dict(rep=i, card=c, labels=a, clusters=int(len(set(a.tolist()) - {-1})), unclustered=int((a == -1).sum())))
    distinct = []                       # list of (representative array, [reps])
    for r in reps:
        for rep_arr, members in distinct:
            if rep_arr.shape == r["labels"].shape and np.array_equal(rep_arr, r["labels"]): members.append(r["rep"]); break
        else: distinct.append((r["labels"], [r["rep"]]))
    pw = []
    for x, y in itertools.combinations(reps, 2):
        d = int((x["labels"] != y["labels"]).sum()); pw.append(dict(a=x["rep"], b=y["rep"], raw_label_diff=d, membership_diff=(0 if d == 0 else membership_diff(x["labels"], y["labels"]))))
    return dict(n_probes=len(reps), per_rep=[dict(rep=r["rep"], card=r["card"], clusters=r["clusters"], unclustered=r["unclustered"]) for r in reps], n_distinct_arrays=len(distinct),
                distinct_groups=[m for _, m in distinct], pairwise=pw, verdict=("CONFIRMED-BASE-ND" if len(distinct) >= 2 else ("NOT CONFIRMED" if len(reps) == PROBES else "INCOMPLETE")))


def final():
    os.makedirs(OUT, exist_ok=True); s = status(); t1 = test1(); P = s["pairs"]
    HO_new_counts = {i: (None if ho_new(i)["labels"] is None else int(len(set(ho_new(i)["labels"].tolist()) - {-1}))) for i in range(1, HO_MAX + 1) if ho_new(i)["labels"] is not None}
    NH_counts = {i: int(len(set(nh_run(i)["labels"].tolist()) - {-1})) for i in range(1, NH_MAX + 1) if nh_run(i)["labels"] is not None}
    old = {k: jl(f"{d}/stage_teacher/loss_trace.json") for k, d in OLD_NH.items()}
    info = {}
    for i in range(1, NH_MAX + 1):
        n = nh_run(i)
        if n["trace"] is not None: info[n["name"]] = {k: (None if not v or len(v) < 50 else float(max(abs(x - y) for x, y in zip(n["trace"], v)))) for k, v in old.items()}
    if P: t2 = "PASS" if P[0]["within"] else "FAIL"; why = f"first matched pair {P[0]['hookoff']} vs {P[0]['nohook']}: max |diff| {P[0]['max_abs_diff']:.6f} vs threshold {THRESH:.6f}"
    elif s["done"]: t2 = "FAIL"; why = "no matched pair within the budget (6 new hook-off attempts, 6 no-hook runs)"
    else: t2 = "INCOMPLETE"; why = "runs still pending"
    res = dict(addendum="reports/phaseUB_addendum_purif_gate.md", thresh=THRESH, test1=t1, test2=dict(verdict=t2, why=why, matched_pairs=P, nohook_clusters=NH_counts, hookoff_new_clusters=HO_new_counts,
               existing_hookoff_clusters={n: (None if ho_old(n, d)["labels"] is None else int(len(set(ho_old(n, d)["labels"].tolist()) - {-1}))) for n, d in EXISTING_HO}, tapped_nohook_vs_old_ABC_max_abs_diff_info=info))
    json.dump(res, open(f"{OUT}/result.json", "w"), indent=1)
    if t2 in ("PASS", "FAIL") and t1["verdict"] != "INCOMPLETE": json.dump(dict(test1=t1["verdict"], test2=t2, why=why), open(f"{OUT}/verdict.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "status"
    print(json.dumps(status() if c == "status" else final(), indent=1, default=str))
