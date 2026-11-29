"""CR2 (post hoc) and CR3 on one state, with the control and K1-SW re-run in this harness.  usage: cr23.py <seed> <epoch> -> phaseCR/cr23_s<seed>_ep<epoch>.json"""
import sys
sys.path.insert(0, "/storage/dd25007/AAS-ideas-cr/tools/partner_cr")
import crlib as C, sim
from crlib import KL, np, json, time
s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
S = KL.KState(s, ep, with_rerank=False); base = S.metrics(np.arange(S.U)); res = dict(seed=s, epoch=ep, arms={}, checks={})
k1 = json.load(open(f"/bhallukah/dd25007/phaseK/k1_s{s}_ep{ep}.json"))
for arm in ("control", "sw", "cr2", "cr3"):
    r = sim.run(S, arm); a = KL.arm_summary(S, r, base); a["seconds"] = round(time.time() - t0, 1); a["questions"] = [[x["unit_a"], x["unit_b"], int(x["answer"])] for x in r["qlog"]]; res["arms"][arm] = a
    if arm in ("control", "sw"):                                     # the copied loop must reproduce the K harness exactly
        ref = k1["arms"][arm]["questions"]; res["checks"][arm] = dict(questions_equal_K1=bool(a["questions"] == ref), macro_equal_K1=bool(a["macro_pair_recovery"] == k1["arms"][arm]["macro_pair_recovery"]))
    print(s, ep, arm, "macro pair rec %.4f merges %d same %d seastar %d (%.0fs)" % (a["macro_pair_recovery"], a["merges_recovered"], a["same"], a["seastar_questions"], a["seconds"]), res["checks"].get(arm, ""), flush=True)
res["cpu_seconds"] = round(C.cpu_seconds(), 1)
json.dump(res, open(f"{C.OUT}/cr23_s{s}_ep{ep}.json", "w"))
