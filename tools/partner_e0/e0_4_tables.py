"""E0.4 tables (markdown) from out/e0_4_logs.json and out/e0_4_offline_{a,b,c}.json / e0_4_offline.json."""
import json, os, numpy as np
E0 = "/bhallukah/dd25007/phaseE0/out"
L = json.load(open(f"{E0}/e0_4_logs.json"))
red = json.load(open(f"{E0}/e0_4_offline.json")).get("redundancy") if os.path.exists(f"{E0}/e0_4_offline.json") else None
c = json.load(open(f"{E0}/e0_4_offline_c.json"))["batch_same_rate_simulated"]
bpath = f"{E0}/e0_4_offline_b.json"; eff = json.load(open(bpath))["consam_effect_offline"] if os.path.exists(bpath) else None
ms = lambda x, f="{:.1f}", k=1.0: (f + " ± " + f).format(np.mean(x) * k, np.std(x, ddof=1) * k)
EP = [0, 10, 20, 30, 40]
print("### E0.4.1 budget headroom\n")
print("Per seed: cap (= the C0 total), final consumed_total, unused (cap − final). `planned` = the ConSam budget of the cycle after the cap rule (`sampler_budget` of `[human-pair-cap]`), `ConSam` = pairs ConSam produced, `unused` = planned − ConSam.\n")
print("| arm | seed | cap | final consumed | unused total | unused % of cap |\n|---|---|---|---|---|---|")
for arm in ("C0", "C_cut", "M_B", "M_DINO"):
    for s in range(4):
        h = L["headroom"][arm][str(s)]; print(f"| {arm} | {s} | {h['cap']} | {h['final_consumed']} | {h['unused_total']} | {100 * h['unused_total'] / h['cap']:.1f} |")
print("\nMean over seeds per cycle (planned budget → ConSam pairs → unused vs planned):\n")
print("| arm | cycle 0 (ep 0) | cycle 1 (ep 10) | cycle 2 (ep 20) | cycle 3 (ep 30) | cycle 4 (ep 40) |\n|---|---|---|---|---|---|")
for arm in ("C_cut", "M_B", "M_DINO"):
    cells = []
    for i, e in enumerate(EP):
        pl = np.mean([L["headroom"][arm][str(s)]["cycles"][i]["planned_budget"] for s in range(4)]); cp = np.mean([L["headroom"][arm][str(s)]["cycles"][i]["consam_pairs"] for s in range(4)])
        cells.append(f"{pl:.0f} → {cp:.0f} → {pl - cp:.0f}")
    print(f"| {arm} | " + " | ".join(cells) + " |")
print("\nPer seed, unused vs planned per cycle (M_B / M_DINO): ")
for arm in ("M_B", "M_DINO"):
    for s in range(4):
        print(f"- {arm} s{s}: " + ", ".join(f"ep{x['epoch']}: {x['unused_vs_planned']}" for x in L["headroom"][arm][str(s)]["cycles"]) + f"; cap − final = {L['headroom'][arm][str(s)]['unused_total']}")
print("\n### E0.4.2 same-rate of the merge questions\n")
print("Per cycle (all 1,250 questions of the cycle), % same, per arm and seed (from the `[merge-queries]` lines):\n")
print("| arm | seed | ep 10 | ep 20 | ep 30 | ep 40 |\n|---|---|---|---|---|---|")
for arm in ("M_B", "M_DINO"):
    for s in range(4):
        print(f"| {arm} | {s} | " + " | ".join(f"{100 * x['same'] / x['asked']:.1f}" for x in L["merge_effect"][arm][str(s)]) + " |")
print("\nSimulated, in batches of 250 questions on the D1 epoch-50 states (PROXY; as-implemented orders; mean over seeds, % same):\n")
print("| order | " + " | ".join(f"{i * 250 + 1}–{(i + 1) * 250}" for i in range(20)) + " |\n|---|" + "---|" * 20)
for name in ("B", "R_DINO", "ORACLE"):
    print(f"| {name} | " + " | ".join(f"{100 * np.mean([c[name][str(s)][i] for s in range(4)]):.0f}" for i in range(20)) + " |")
print("\n### E0.4.3 ConSam's own answers per cycle\n")
print("% of ConSam's pairs answered 'same' (ML), mean ± sd over 4 seeds, and the mean number of pairs:\n")
print("| arm | cycle 0 (ep 0) | cycle 1 (ep 10) | cycle 2 (ep 20) | cycle 3 (ep 30) | cycle 4 (ep 40) |\n|---|---|---|---|---|---|")
for arm in ("C0", "C_cut", "M_B", "M_DINO"):
    cells = []
    for i in range(5):
        v = [L["consam_same"][arm][str(s)][i] for s in range(4)]
        cells.append(ms([x["same_share"] for x in v], k=100) + f" (n≈{np.mean([x['consam_pairs'] for x in v]):.0f})")
    print(f"| {arm} | " + " | ".join(cells) + " |")
if red:
    print("\nRedundant ConSam pairs: share of the cycle's ConSam pairs already implied by the answers of EARLIER cycles (ML: endpoints already in one ML component; CL: the two components already separated by an earlier CL), mean ± sd %, pooled ML+CL:\n")
    print("| arm | cycle 1 (ep 10) | cycle 2 (ep 20) | cycle 3 (ep 30) | cycle 4 (ep 40) |\n|---|---|---|---|---|")
    for arm in ("C0", "C_cut", "M_B", "M_DINO"):
        cells = []
        for i in range(1, 5):
            v = [red[arm][str(s)][i] for s in range(4)]
            cells.append(ms([(x["ml_implied_same"] + x["cl_implied_different"]) / (x["ml"] + x["cl"]) for x in v], k=100, f="{:.2f}"))
        print(f"| {arm} | " + " | ".join(cells) + " |")
    print("\nSame, ML pairs only (implied same / ML pairs of the cycle), mean %:\n")
    print("| arm | ep 10 | ep 20 | ep 30 | ep 40 |\n|---|---|---|---|---|")
    for arm in ("C0", "C_cut", "M_B", "M_DINO"):
        print(f"| {arm} | " + " | ".join(f"{100 * np.mean([red[arm][str(s)][i]['ml_implied_same'] / red[arm][str(s)][i]['ml'] for s in range(4)]):.2f}" for i in range(1, 5)) + " |")
    print("\nProxy: share of the cycle's ConSam pairs whose endpoints carried the same pseudo-label in the labels saved 10 epochs EARLIER (epochs 20–40 only; the labels at the cycle itself, before the answers, were not saved), ML / CL, mean %:\n")
    print("| arm | ep 20 ML | ep 20 CL | ep 30 ML | ep 30 CL | ep 40 ML | ep 40 CL |\n|---|---|---|---|---|---|---|")
    for arm in ("C0", "C_cut", "M_B", "M_DINO"):
        cells = []
        for i in (2, 3, 4):
            cells.append(f"{100 * np.mean([red[arm][str(s)][i]['proxy_ml_same_label_10_epochs_earlier'] / red[arm][str(s)][i]['ml'] for s in range(4)]):.1f}")
            cells.append(f"{100 * np.mean([red[arm][str(s)][i]['proxy_cl_same_label_10_epochs_earlier'] / red[arm][str(s)][i]['cl'] for s in range(4)]):.1f}")
        print(f"| {arm} | " + " | ".join(cells) + " |")
print("\n### E0.4.4 effective merges per question\n")
print("Merge questions in M_B / M_DINO: units before → after the merge step (after the CL repair), per question asked and per 'same' answer; mean ± sd over seeds:\n")
print("| arm | cycle | asked | same | units removed | per question | per 'same' answer |\n|---|---|---|---|---|---|---|")
for arm in ("M_B", "M_DINO"):
    for i, e in enumerate((10, 20, 30, 40)):
        v = [L["merge_effect"][arm][str(s)][i] for s in range(4)]
        print(f"| {arm} | ep {e} | 1250 | {np.mean([x['same'] for x in v]):.0f} | {ms([x['units_merged'] for x in v], f='{:.0f}')} | {ms([x['per_question'] for x in v], f='{:.3f}')} | {ms([x['per_same_answer'] for x in v], f='{:.3f}')} |")
if eff:
    print("\nConSam's questions (C0 constraints cut at the cycle boundaries, applied at the D1 epoch-50 state with the same pre-constraint clustering; units after NP3 / CL repair without vs with the cycle's answers; mean ± sd over seeds):\n")
    print("| cycle | questions | ML | net units removed | per question | units merged (joined) | per question | units split | per question |\n|---|---|---|---|---|---|---|---|---|")
    for k, e in enumerate(EP):
        v = [eff[str(s)]["rows"][k] for s in range(4)]
        print(f"| {k} (ep {e}) | {np.mean([x['questions'] for x in v]):.0f} | {np.mean([x['ml'] for x in v]):.0f} | {ms([x['units_removed'] for x in v], f='{:.0f}')} | {ms([x['per_question'] for x in v], f='{:.3f}')} | {ms([x['merges'] for x in v], f='{:.0f}')} | {ms([x['merges_per_question'] for x in v], f='{:.3f}')} | {ms([x['splits'] for x in v], f='{:.0f}')} | {ms([x['splits_per_question'] for x in v], f='{:.3f}')} |")
    print("\nunits with no constraints at all:", [eff[str(s)]["units_without_constraints"] for s in range(4)])
print("\nM_B / M_DINO logs, approximate (units at epoch e−1 [clusters + un-clustered] minus the units right after ConSam's answers [`units_before` of the merge step]; includes one epoch of feature drift), mean over seeds:\n")
print("| arm | cycle | ConSam pairs | ML | approx. units removed | per ConSam pair |\n|---|---|---|---|---|---|")
for arm in ("M_B", "M_DINO"):
    for i, e in enumerate((10, 20, 30, 40)):
        v = [L["consam_effect_proxy"][arm][str(s)][i] for s in range(4)]
        print(f"| {arm} | ep {e} | {np.mean([x['consam_pairs'] for x in v]):.0f} | {np.mean([x['ml'] for x in v]):.0f} | {ms([x['delta'] for x in v], f='{:.0f}')} | {np.mean([x['delta'] / x['consam_pairs'] for x in v]):.3f} |")
