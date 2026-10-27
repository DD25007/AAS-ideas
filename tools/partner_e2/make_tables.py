"""markdown fragments for reports/phaseE2_diagnosis.md from <E2>/out/*.json  (CPU)"""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L
import numpy as np
O = L.E2D + "/out"; J = lambda n: json.load(open(f"{O}/{n}.json"))
f3 = lambda v: "–" if v is None else f"{v:.3f}"
print("### T2 cliffs"); c2, c2b, c2c, c2e = J("e2_2"), J("e2_2b"), J("e2_2c"), J("e2_2e")
print("| run | cycle | batch | same-rate (n) | datasets of the 250 questions | species | scorer | mean logged P(same) | merges still obtainable at the batch start: medoid / unit level | previous batch: same-rate, mean P, merges obtainable (medoid) | class |\n|---|---|---|---|---|---|---|---|---|---|---|")
for x in c2:
    d = x["cliff"]["desc"]; p = x.get("prev"); dsn = ", ".join(f"{k} {v}" for k, v in list(d["datasets"].items())[:3])
    print(f"| M_FR s{x['seed']} | {x['cycle']} (ep {x['epoch']}) | {x['batch']}{' (partial)' if x['partial'] else ''} | {d['rate']:.3f} ({d['n']}) | {dsn} | {', '.join(f'{k} {v}' for k, v in d['species'].items())} | {', '.join(f'{k} {v}' for k, v in d['scorer'].items())} | {f3(d['mean_p_same'])} | {x['cliff']['remaining']['merges_medoid']} / {x['cliff']['remaining']['merges_unit']} | {p['desc']['rate']:.3f}, {f3(p['desc']['mean_p_same'])}, {p['remaining']['merges_medoid']} | {x['class_medoid']} |")
print("\n### T2b ranks")
print("| run | pool pairs still askable | of them 'same' (medoid) | rank of those under the scorer: min / median | within top 1,000 / 5,000 | top-250 of the remaining: share 'same' | pairs with P ≥ 0.99 (share 'same') | asked pairs inside the replayed top-n / top-(n+50) of the batch (n = its size) |\n|---|---|---|---|---|---|---|---|")
for x in c2b:
    m = x["medoid_same_remaining"]; fd = x["fidelity"]; n = fd["asked_in_top_n"]
    print(f"| s{x['seed']} ep{x['epoch']} b{x['batch']} | {fd['n_askable_remaining']} | {m['n']} | {m['rank_min']} / {m['rank_median']:.0f} | {m['within']['1000']} / {m['within']['5000']} | {x['precision_of_top_remaining']['250']['medoid_same']:.3f} | {x['remaining_p_ge_099']['n']} ({f3(x['remaining_p_ge_099']['medoid_same_share'])}) | {n} / {fd['asked_in_top_n_plus_50']} of {x['cliff_batch'] and (119 if x['partial'] else 250)} |")
print("\n### T2c models")
print("| run | species | model at the batch start: answers, same / different | DINOv2-cosine coefficient | refit after the batch: same / different, DINOv2 coefficient |\n|---|---|---|---|---|")
for x in c2c:
    u, n = x["used"], x.get("next")
    print(f"| s{x['seed']} ep{x['epoch']} b{x['batch']} | {x['species']} ({x['dataset']}) | {u['n_answers']}: {u['n_same']} / {u['n_diff']} | {u['coef']['cos_dino']:+.3f} | {n['n_same']} / {n['n_diff']}, {n['coef']['cos_dino']:+.3f} |")
print("\n### T2e alternative orders (top-250 share answered 'same', whole pool)")
print("| run | as used | pooled model of the same refit | DINOv2 cosine | memory-bank cosine | R_DINO order |\n|---|---|---|---|---|---|")
for x in c2e:
    t = x["top250"]; print(f"| s{x['seed']} ep{x['epoch']} b{x['batch']} ({x['main_dataset']}) | " + " | ".join(f"{t[k]['whole_pool']:.3f}" for k in ("as_used", "pooled_model", "dino_cosine", "mem_cosine", "R_DINO_order")) + " |")
print("\n### T3")
d3 = J("e2_3"); print("| seed | cycle | s_k | M_FU batch same-rates (250 each) | first batch below s_k | late questions | late 'different' (share) | next-state CL pairs inside one cluster (all / late) |\n|---|---|---|---|---|---|---|---|")
for s in "0123":
    for ep in ("10", "20", "30", "40"):
        r = d3[s][ep]; print(f"| {s} | {int(ep)//10} | {r['s_k']:.3f} | {r['batch_rates']} | {r['jstar'] if r['jstar'] is not None else 'none'} | {r['n_late']} | {r['late_diff']} ({'–' if r['late_diff_share'] is None else format(r['late_diff_share'], '.2f')}) | {r.get('next_state_cl_inside_one_cluster_all', 'n/a')} / {r.get('next_state_cl_inside_one_cluster_late', 'n/a')} |")
byc = collections.defaultdict(lambda: [0, 0, 0])
for s in "0123":
    for ep in ("10", "20", "30", "40"):
        r = d3[s][ep]; byc[ep][0] += r["n_late"]; byc[ep][1] += r["late_diff"]; byc[ep][2] += r["late_same"]
print("late by cycle (late, different, same):", {k: v for k, v in byc.items()}); print(d3["aggregate"]["totals"])
print("late by dataset:", sorted(((k, v) for k, v in d3["aggregate"]["late_by_dataset"].items()), key=lambda kv: -(kv[1].get("diff", 0) + kv[1].get("same", 0))))
print("candidates:", json.dumps(d3["aggregate"]["candidates"], indent=0))
print("\n### T4 seastar")
d4 = J("e2_4"); sea = d4["seastar"]
for arm in ("M_DINO", "M_FU", "M_FR"):
    for ep in ("10", "20", "30", "40"):
        rows = [sea[arm][s][ep] for s in "0123"]
        q = [r["questions"] for r in rows]; sm = [r["same"] for r in rows]
        extra = f" | {[r['needed_pre'] for r in rows]} | {[r['needed_post'] for r in rows]} | {[round(100 * r['recovered_share'], 1) for r in rows]} |" if "needed_pre" in rows[0] else " | – | – | – |"
        print(f"| {arm} | {int(ep)//10} | {q} (mean {np.mean(q):.0f}; {100*np.mean([r['share_of_cycle_questions'] for r in rows]):.1f} % of the cycle's questions) | {sm} | {[round(100*r['same_rate'],0) if r['same_rate'] is not None else None for r in rows]}{extra}")
print("\nAUC")
A = d4["auc"]
for arm in ("M_FU", "M_FR"):
    for sp in ("sea star", "cat", "dog", "cow", "polar bear", "chicken", "sea turtle", "macaque"):
        w = [a for a in A if a["arm"] == arm and a["species"] == sp]
        if not w: print(f"| {arm} | {sp} | 0 | – | – | – |"); continue
        g = lambda k: f"{np.mean([a[k] for a in w]):.3f} ± {np.std([a[k] for a in w], ddof=1) if len(w) > 1 else float('nan'):.3f}"
        print(f"| {arm} | {sp} | {len(w)} (n per window {int(np.median([a['n'] for a in w]))} median) | {g('auc_model')} | {g('auc_dino')} | {g('auc_mem')} |")
for arm in ("M_FU", "M_FR"):
    w = [a for a in A if a["arm"] == arm]; print(arm, "all species windows", len(w), "model>dino", sum(a["auc_model"] > a["auc_dino"] for a in w), "model>mem", sum(a["auc_model"] > a["auc_mem"] for a in w), "mean", np.mean([a["auc_model"] for a in w]), np.mean([a["auc_dino"] for a in w]), np.mean([a["auc_mem"] for a in w]))
print("\n### T5")
d5 = J("e2_5")
for arm in ("M_DINO", "M_FU", "M_FR"):
    for s in "0123":
        r = d5[arm][s]; c = r["cycles"]
        print(f"| {arm} | {s} | {r['cap']} | {r['final']} | {r['unused']} | " + " | ".join(f"{x['shortfall']}" for x in c) + " | " + " | ".join(f"{x['merge_budget']}/{x['merge_asked']}" for x in c) + " |")
print("\n### T6"); print(json.dumps({k: v for k, v in J("e2_6").items() if k != "per_dataset"}, indent=0))
