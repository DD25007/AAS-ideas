"""E1.3 gates 1 and 2 (CPU).  The in-run ordering code (infra/merge_fuse.ask_fuse) is fed each E0 state (labels P, features, C0 epoch-40 constraints, rerank of the state, DINO cache,
species) with the E1.0 FUSE* (= FUSE_U) answer stream as forced answers.  usage: gate_offline.py <seed>.   Output /bhallukah/dd25007/phaseE1/gates/offline_s{seed}.json
  gate 1  its questions (the medoid image pairs, in order) are identical to E1.0's FUSE_U simulation for 5,000 questions; also with the free ground-truth answers; also its first
          1,250 equal infra/merge_oracle.ask(dino20) (the D3 path);  the answer stream's `same` flags equal the E1.0 ones.
  gate 2  permuted ground truth (3 permutations): with the real answers forced the question sequence is identical to the unpermuted run; with free (permuted-GT) answers it is identical
          up to and including the first changed answer.
  extra   the multi-cycle path (non-empty history, scorer from the first question) and the routing path run end to end."""
import os, sys, json, time
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e0")
from e0lib import *
from infra import merge_fuse as MF
T0 = time.time()
def log(*a): print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
s = int(sys.argv[1]); st = load_state(s, with_rerank=True)
E10 = json.load(open(f"/bhallukah/dd25007/phaseE1/out/e10_s{s}.json"))
sim_q = [(x[0], x[1]) for x in E10["FUSE_U_questions"]]; sim_same = [x[2] for x in E10["FUSE_U_questions"]]
assert len(sim_q) == 5000
rer = np.asarray(st["rerank"])
def run(gt, forced=None, q=5000, hist=None, route=None, sel="full"):
    return MF.ask_fuse(st["P"], st["feat"], st["ml"], st["cl"], gt, st["ds"], st["ds_names"], st["species_img"], rer, st["dino"], hist or MF.History(), q, selection=sel, route=route, forced_answers=forced)
res = dict(seed=s)
A = run(st["gt"], forced=sim_same); qa = [(x[0], x[1]) for x in A["answers"]]
res["gate1_forced_stream_identical_5000"] = qa == sim_q; res["gate1_first_difference"] = next((i for i, (x, y) in enumerate(zip(qa, sim_q)) if x != y), None)
B = run(st["gt"]); qb = [(x[0], x[1]) for x in B["answers"]]
res["gate1_free_gt_identical_5000"] = qb == sim_q and [x[2] for x in B["answers"]] == sim_same
ans, stats = MO.ask(st["P"], st["feat"], st["ml"], st["cl"], st["gt"], st["ds"], 1250, mode="dino20", dino=st["dino"])
res["gate1_first1250_equal_dino20_ask"] = [(x[0], x[1]) for x in ans] == qa[:1250]
log("gate 1", {k: v for k, v in res.items() if k.startswith("gate1")}); assert all(v for k, v in res.items() if k.startswith("gate1") and k != "gate1_first_difference")
out = []
for ps in (1, 2, 3):
    gt_p = st["gt"][np.random.default_rng(ps).permutation(len(st["gt"]))]
    F = run(gt_p, forced=[x[2] for x in A["answers"]]); P_ = run(gt_p)
    qf, qp = [(x[0], x[1]) for x in F["answers"]], [(x[0], x[1]) for x in P_["answers"]]
    fd = next((i for i, (x, y) in enumerate(zip(qa, qp)) if x != y), None); fa = next((i for i, (x, y) in enumerate(zip(A["answers"], P_["answers"])) if x[2] != y[2]), None)
    out.append(dict(perm_seed=ps, forced_identical=qf == qa, first_divergence_free=fd, first_changed_answer=fa, identical_through_first_changed_answer=(fd is None) or (fa is None) or fd > fa, same_real=sum(x[2] for x in A["answers"]), same_perm=sum(x[2] for x in P_["answers"])))
    log("gate 2", out[-1])
res["gate2"] = out; assert all(r["forced_identical"] and r["identical_through_first_changed_answer"] for r in out)
# extra: history path (cycle 2 with the cycle-1 history) and routing path
H = run(st["gt"], q=1250)["history"]
C = run(st["gt"], q=500, hist=H)
res["extra_history_path"] = dict(history=len(H), first_scorer=C["qlog"][0]["scorer"], scorers=sorted(set(q["scorer"] for q in C["qlog"])), asked=len(C["answers"]), stop=C["stop"])
assert C["qlog"][0]["scorer"] != "R_DINO" and len(C["answers"]) == 500
Rt = run(st["gt"], q=2000, route=dict(s_k=0.35, B_k=2000, k=1))
res["extra_routing_path"] = dict(asked=len(Rt["answers"]), stop=Rt["stop"], routing=Rt["routing"])
log("extra", res["extra_history_path"], res["extra_routing_path"])
json.dump(res, open(f"/bhallukah/dd25007/phaseE1/gates/offline_s{s}.json", "w"), indent=1, default=str)
log("saved")
