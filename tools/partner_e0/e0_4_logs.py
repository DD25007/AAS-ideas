"""E0.4 from existing logs (CPU, no new runs): items 1 (budget headroom), 3 (ConSam's same share, per arm and cycle) and the log-derivable part of 4 (merge questions' effect).
Arms: C0 (Phase A archive logs), C_cut (D4), M_B, M_DINO (D3).  Output /bhallukah/dd25007/phaseE0/out/e0_4_logs.json."""
import glob, json, re, sys, os, importlib.util
import numpy as np
def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
M2 = _load("monitor_d2", "/storage/dd25007/AAS-ideas/tools/partner_d2/monitor.py")
EPOCHS = (0, 10, 20, 30, 40)
CAP = M2.CAP
RUNS = {"M_B": "/bhallukah/dd25007/phaseD3/runs/M_B/s{s}", "M_DINO": "/bhallukah/dd25007/phaseD3/runs/M_DINO/s{s}", "C_cut": "/bhallukah/dd25007/phaseD4/runs/C_cut/s{s}"}


def logs_of(arm, s):
    if arm == "C0": return list(M2.C0_LOGS[s])
    d = RUNS[arm].format(s=s)
    return sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0]))


def parse(arm, s):
    pre, post, cap, merge, stat = {}, {}, {}, {}, {}
    for f in logs_of(arm, s):
        ep_cap = None
        for l in open(f, errors="replace"):
            if "[record] " in l:
                r = json.loads(l.split("[record] ", 1)[1])
                (post if r.get("stage") == "after_merge" else pre)[r["epoch"]] = r
            elif "[human-pair-cap] " in l:
                r = json.loads(l.split("[human-pair-cap] ", 1)[1]); cap[r["epoch"]] = r; ep_cap = r["epoch"]
            elif "[merge-queries] " in l:
                merge[ep_cap] = json.loads(l.split("[merge-queries] ", 1)[1])
            elif "==> Statistics for epoch" in l:
                m = re.search(r"Statistics for epoch (\d+): (\d+) clusters, (\d+) un-clustered", l)
                if m: stat[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
    return pre, post, cap, merge, stat


out = {"headroom": {}, "consam_same": {}, "merge_effect": {}, "consam_effect_proxy": {}}
for arm in ("C0", "C_cut", "M_B", "M_DINO"):
    for s in range(4):
        pre, post, cap, merge, stat = parse(arm, s)
        assert sorted(pre) == list(EPOCHS), (arm, s, sorted(pre))
        # ConSam's own pairs and ML / CL split per cycle (pre-merge records)
        prev_tot = prev_ml = prev_cl = 0; rows = []
        for e in EPOCHS:
            r = pre[e]; n = r["consumed_total"] - prev_tot; ml = r["ml_total"] - prev_ml; cl = r["cl_total"] - prev_cl
            rows.append(dict(epoch=e, consam_pairs=n, ml=ml, cl=cl, same_share=ml / n))
            q = post.get(e, r); prev_tot, prev_ml, prev_cl = q["consumed_total"], q["ml_total"], q["cl_total"]
        out["consam_same"].setdefault(arm, {})[s] = rows
        final = (post.get(40) or pre[40])["consumed_total"]
        h = dict(cap=CAP[s], final_consumed=final, unused_total=CAP[s] - final)
        if arm in ("M_B", "M_DINO", "C_cut"):
            cyc = []
            for e, row in zip(EPOCHS, rows):
                c = cap[e]; cyc.append(dict(epoch=e, planned_budget=c["sampler_budget"], base_budget=c["base_budget"], consam_pairs=row["consam_pairs"], unused_vs_planned=c["sampler_budget"] - row["consam_pairs"],
                                            cap_allowed=c["allowed"], reserved_merge=c["reserved_merge_questions"]))
            h["cycles"] = cyc
        out["headroom"].setdefault(arm, {})[s] = h
        if arm in ("M_B", "M_DINO"):
            me = []
            for e in (10, 20, 30, 40):
                m = merge[e]; ub, ua = m["units_before"], m["units_after"]
                me.append(dict(epoch=e, asked=m["asked"], same=m["same"], different=m["different"], units_before=ub, units_after=ua, units_merged=ub - ua, per_question=(ub - ua) / m["asked"],
                               per_same_answer=(ub - ua) / m["same"] if m["same"] else None))
            out["merge_effect"].setdefault(arm, {})[s] = me
            # proxy for ConSam's effect: units at epoch e-1 (clusters + un-clustered, constraints of earlier cycles) minus the units just after ConSam's answers (merge-step `units_before`)
            px = []
            for e, row in zip((10, 20, 30, 40), rows[1:]):
                u_prev = sum(stat[e - 1]); ub = merge[e]["units_before"]
                px.append(dict(epoch=e, units_epoch_before=u_prev, units_after_consam=ub, delta=u_prev - ub, consam_pairs=row["consam_pairs"], ml=row["ml"], cl=row["cl"]))
            out["consam_effect_proxy"].setdefault(arm, {})[s] = px
json.dump(out, open("/bhallukah/dd25007/phaseE0/out/e0_4_logs.json", "w"), indent=1)
print("ok")
for arm in out["headroom"]:
    print(arm, {s: (v["final_consumed"], v["unused_total"]) for s, v in out["headroom"][arm].items()})
