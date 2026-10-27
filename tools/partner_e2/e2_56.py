"""E2.5 budget spent and E2.6 post-hoc M_FU vs M_B (CPU).  usage: e2_56.py -> <E2>/out/e2_5.json, e2_6.json
E2.5: per arm (M_FU, M_FR, M_DINO), seed and cycle: allowed = the ConSam sampler budget the cap logic gave the cycle (record 'human_pair_cap.sampler_budget'), ConSam used = pairs ConSam
 selected itself (consumed before the merge step - consumed at the end of the previous cycle), merge allowance (M_FU / M_DINO: 1,250 reserved and asked; M_FR: B_k, not reserved) and asked,
 shortfall = allowed - ConSam used (the record's 'shortfall'; it is carried into the next cycle's allowance), consumed after the cycle.  Unused at the end = cap - final consumed.
E2.6 (POST HOC, NOT PRE-REGISTERED): M_FU vs M_B (D3), macro and micro mAP, exact two-sided permutation test over 70 splits, per-seed values."""
import sys, json, importlib.util
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L
import numpy as np
def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
E2m = _load("eval_d2", "/storage/dd25007/AAS-ideas/tools/partner_d2/evaluate.py"); E1e = _load("eval_e1", "/storage/dd25007/AAS-ideas/tools/partner_e1/evaluate.py")
res = {}
for arm in ("M_FU", "M_FR", "M_DINO"):
    res[arm] = {}
    for s in L.SEEDS:
        recs = L.records(arm, s); rows = []; prev = recs[0]["consumed_total"]
        for r in recs[1:]:
            h = r["human_pair_cap"]; mq = r["merge"]; used = r["consam_consumed_total_before_merge"] - prev
            rt = mq.get("routing")
            rows.append(dict(epoch=r["epoch"], allowed=h["sampler_budget"], reserved=h["reserved_merge_questions"], consam_used=used, shortfall=r["shortfall"], merge_budget=(rt["B_k"] if rt else mq["q_max"] if "q_max" in mq else 1250), merge_asked=mq["asked"], consumed_after=r["consumed_total"]))
            assert r["shortfall"] == h["sampler_budget"] - used, (arm, s, r["epoch"], r["shortfall"], h["sampler_budget"], used)
            prev = r["consumed_total"]
        res[arm][s] = dict(cap=L.C0_TOTAL[s], final=recs[-1]["consumed_total"], unused=L.C0_TOTAL[s] - recs[-1]["consumed_total"], cycles=rows)
        print(arm, s, "cap", L.C0_TOTAL[s], "final", recs[-1]["consumed_total"], "unused", res[arm][s]["unused"], "| last-cycle allowed", rows[-1]["allowed"], "ConSam used", rows[-1]["consam_used"], "shortfall", rows[-1]["shortfall"], "merge asked", rows[-1]["merge_asked"])
json.dump(res, open(f"{L.E2D}/out/e2_5.json", "w"), indent=1)
for arm in res: print(arm, "unused per seed", [res[arm][s]["unused"] for s in L.SEEDS], "mean", np.mean([res[arm][s]["unused"] for s in L.SEEDS]))
# E2.6
mo, tot, rec, chk = E1e.load("M_FU")
D3roots = E1e.ROOT; E1e.ROOT["M_B"] = E1e.D3
mb, totb, recb, chkb = E1e.load("M_B")
C0 = json.load(open(E2m.C0_TABLE)); ds = sorted(C0["C0_s0"]["mAP"])
macro = lambda t: float(np.mean([t["mAP"][k] for k in ds]))
Mfu = [macro(mo[s]) for s in L.SEEDS]; Mb = [macro(mb[s]) for s in L.SEEDS]; ufu = [mo[s]["micro"] for s in L.SEEDS]; ub = [mb[s]["micro"] for s in L.SEEDS]
p, n = E2m.perm_p(Mfu, Mb); pu, _ = E2m.perm_p(ufu, ub)
r6 = dict(macro_M_FU=Mfu, macro_M_B=Mb, micro_M_FU=ufu, micro_M_B=ub, macro_diff_pp=(np.mean(Mfu) - np.mean(Mb)) * 100, macro_p=p, splits=n, macro_g=E2m.hedges_g(Mfu, Mb), micro_diff_pp=(np.mean(ufu) - np.mean(ub)) * 100, micro_p=pu, micro_g=E2m.hedges_g(ufu, ub),
          pairs_M_FU=[tot[s] for s in L.SEEDS], pairs_M_B=[totb[s] for s in L.SEEDS],
          per_dataset={k: dict(M_FU=[mo[s]["mAP"][k] for s in L.SEEDS], M_B=[mb[s]["mAP"][k] for s in L.SEEDS]) for k in ds})
json.dump(r6, open(f"{L.E2D}/out/e2_6.json", "w"), indent=1)
print("E2.6 POST HOC: M_FU macro", E2m.ms(Mfu), "M_B macro", E2m.ms(Mb), f"diff {r6['macro_diff_pp']:+.2f} pp p {p:.4f} ({n} splits) g {r6['macro_g']:.2f}; micro M_FU {E2m.ms(ufu)} M_B {E2m.ms(ub)} diff {r6['micro_diff_pp']:+.2f} pp p {pu:.4f} g {r6['micro_g']:.2f}")
print("per-seed macro M_FU", [round(100 * x, 2) for x in Mfu], "M_B", [round(100 * x, 2) for x in Mb], "per-seed micro M_FU", [round(100 * x, 2) for x in ufu], "M_B", [round(100 * x, 2) for x in ub], "pairs", r6["pairs_M_FU"], r6["pairs_M_B"])
for k in ds: print(f"  {k:28s} M_FU {np.mean(r6['per_dataset'][k]['M_FU'])*100:6.2f}  M_B {np.mean(r6['per_dataset'][k]['M_B'])*100:6.2f}  diff {(np.mean(r6['per_dataset'][k]['M_FU'])-np.mean(r6['per_dataset'][k]['M_B']))*100:+.2f}")
