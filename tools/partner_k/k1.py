"""K1 on one state: control (M_FU order), K1-SW (P*|A||B|), K1-SQ (P*sqrt(|A||B|)).  usage: k1.py <seed> <epoch> -> /bhallukah/dd25007/phaseK/k1_s<seed>_ep<epoch>.json"""
import sys, json, time
sys.path.insert(0, "/storage/dd25007/AAS-ideas-k/tools/partner_k")
import klib as KL, numpy as np
s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
S = KL.KState(s, ep, with_rerank=False); base = S.metrics(np.arange(S.U)); res = dict(seed=s, epoch=ep, cycle=S.cycle, dup_removed=KL.dup_removed(S), arms={}, base_pooled=KL.derived(KL.pooled(base)))
for arm in ("control", "sw", "sq"):
    r = S.run_arm(arm); res["arms"][arm] = KL.arm_summary(S, r, base); res["arms"][arm]["seconds"] = round(time.time() - t0, 1)
    res["arms"][arm]["questions"] = [[x["unit_a"], x["unit_b"], int(x["answer"])] for x in r["qlog"]]
    a = res["arms"][arm]; print(s, ep, arm, "macro pair rec %.4f pooled %.4f merges %d same %d seastar %d" % (a["macro_pair_recovery"], a["pooled_pair_recovery"], a["merges_recovered"], a["same"], a["seastar_questions"]), flush=True)
json.dump(res, open(f"/bhallukah/dd25007/phaseK/k1_s{s}_ep{ep}.json", "w"))
