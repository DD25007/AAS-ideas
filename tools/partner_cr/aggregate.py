"""Phase CR aggregation: applies the preregistered rules (prereg + addendum 1) mechanically.  Writes /bhallukah/dd25007/phaseCR/cr_result.json and report_tables.md.  usage: aggregate.py"""
import json, os, collections
import numpy as np
OUT = "/bhallukah/dd25007/phaseCR"; STATES = [(s, e) for s in range(4) for e in (20, 30, 40)]; SEA = "SeaStarReID2023"; CLASSES = ("1-1", "1-many", "many-many")
ld = lambda pat, s, e: json.load(open(f"{OUT}/{pat}_s{s}_ep{e}.json")) if os.path.exists(f"{OUT}/{pat}_s{s}_ep{e}.json") else None
R = {}; T = []
def tab(head, rows): return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows) + "\n"
f4 = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"
pc = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"

# ---------------------------------------------------------------- G0
g0 = {st: ld("g0", *st) for st in STATES}
R["G0"] = dict(states=sum(1 for v in g0.values() if v), pass_=sum(1 for v in g0.values() if v and v["G0_pass"]), per_state={f"s{s}_ep{e}": v for (s, e), v in g0.items() if v})
T.append("### G0 (per state)\n" + tab(["seed", "epoch", "candidates", "candidate list bitwise", "infra: pairs / answers / max abs P diff", "K loop: pairs / answers / max abs P diff", "pass"],
    [[s, e, v["n_candidates"], v["candidates_bitwise"], f'{v["infra"]["pairs_identical"]} / {v["infra"]["answers_identical"]} / {v["infra"]["p_max_abs_diff"]:.1e}', f'{v["kloop"]["pairs_identical"]} / {v["kloop"]["answers_identical"]} / {v["kloop"]["p_max_abs_diff"]:.1e}', v["G0_pass"]] for (s, e), v in g0.items() if v]))

# ---------------------------------------------------------------- CR0
c0 = {st: ld("cr0", *st) for st in STATES}; c0 = {k: v for k, v in c0.items() if v}
if c0:
    dsn = list(next(iter(c0.values()))["N_by_dataset"].keys()); nd = len(dsn); sea = dsn.index(SEA)
    A = {st: {p: np.array(v["decomp"][p]) for p in "abc"} for st, v in c0.items()}; Nn = {st: np.array(v["decomp"]["N"]) for st, v in c0.items()}
    rows = []; macro_state = {}
    for st in STATES:
        if st not in c0: continue
        a, b, c, N = A[st]["a"], A[st]["b"], A[st]["c"], Nn[st]; m = N > 0
        mac = [float(np.mean((x / np.where(N > 0, N, 1))[m])) for x in (a, b, c)]; macro_state[st] = mac
        rows.append([st[0], st[1], int(N.sum()), int(a.sum()), int(b.sum()), int(c.sum()), pc(a.sum() / N.sum()), pc(b.sum() / N.sum()), pc(c.sum() / N.sum()), pc(mac[0]), pc(mac[1]), pc(mac[2]), c0[st]["control"]["merges_recovered"]])
    T.append("### CR0 per state: needed merges N split into (a) not in the candidate union, (b) in the union but not asked, (c) asked (shares in % of N; macro = mean over the datasets with N > 0)\n" +
             tab(["seed", "epoch", "N", "(a)", "(b)", "(c)", "(a) %", "(b) %", "(c) %", "macro (a) %", "macro (b) %", "macro (c) %", "merges the control realises"], rows))
    Ns = sum(N.sum() for N in Nn.values()); ta, tb, tc = [sum(A[st][p].sum() for st in A) for p in "abc"]
    Nd = sum(Nn[st] for st in Nn); ad, bd, cd = [sum(A[st][p] for st in A) for p in "abc"]
    macro_ds = [float(np.mean((x / np.where(Nd > 0, Nd, 1))[Nd > 0])) for x in (ad, bd, cd)]
    R["CR0"] = dict(N=int(Ns), a=int(ta), b=int(tb), c=int(tc), a_share=float(ta / Ns), b_share=float(tb / Ns), c_share=float(tc / Ns), macro_over_13_datasets=dict(a=macro_ds[0], b=macro_ds[1], c=macro_ds[2]),
                    macro_state_mean=dict(a=float(np.mean([v[0] for v in macro_state.values()])), b=float(np.mean([v[1] for v in macro_state.values()])), c=float(np.mean([v[2] for v in macro_state.values()]))),
                    realised_control_merges=int(sum(v["control"]["merges_recovered"] for v in c0.values())))
    rows = [[d, int(Nd[i]), int(ad[i]), int(bd[i]), int(cd[i]), pc(ad[i] / Nd[i] if Nd[i] else np.nan), pc(bd[i] / Nd[i] if Nd[i] else np.nan), pc(cd[i] / Nd[i] if Nd[i] else np.nan)] for i, d in enumerate(dsn)]
    rows.append(["**pooled (micro)**", int(Ns), int(ta), int(tb), int(tc), pc(ta / Ns), pc(tb / Ns), pc(tc / Ns)]); rows.append(["**macro (13 datasets)**", "", "", "", "", pc(macro_ds[0]), pc(macro_ds[1]), pc(macro_ds[2])])
    T.append("### CR0 per dataset (counts summed over the 12 states)\n" + tab(["dataset", "N", "(a)", "(b)", "(c)", "(a) %", "(b) %", "(c) %"], rows))
    # size classes
    cl = {p: {k: sum(np.array(v["decomp"]["classes"][p][k]).sum() for v in c0.values()) for k in CLASSES} for p in "abc"}
    rows = [[k, int(sum(cl[p][k] for p in "abc")), int(cl["a"][k]), int(cl["b"][k]), int(cl["c"][k]), pc(cl["a"][k] / max(1, sum(cl[p][k] for p in "abc"))), pc(cl["b"][k] / max(1, sum(cl[p][k] for p in "abc"))), pc(cl["c"][k] / max(1, sum(cl[p][k] for p in "abc")))] for k in CLASSES]
    R["CR0"]["classes"] = {p: {k: int(v) for k, v in cl[p].items()} for p in "abc"}
    T.append("### CR0 by unit-size class of the merge (pooled over the 12 states)\n" + tab(["class", "N", "(a)", "(b)", "(c)", "(a) %", "(b) %", "(c) %"], rows))
    # yes rate
    ak = [v["asked"] for v in c0.values()]; n_ask = sum(x["n"] for x in ak); n_id = sum(x["identity_pairs"] for x in ak); y_all = sum(x["yes_all"] for x in ak); y_id = sum(x["yes_among_identity_pairs"] for x in ak)
    R["CR0"]["asked"] = dict(n=n_ask, identity_pairs=n_id, identity_share=n_id / n_ask, yes_all=y_all, yes_rate_all=y_all / n_ask, yes_among_identity=y_id, yes_rate_identity_pairs=y_id / n_id)
    rows = []
    for i, d in enumerate(dsn):
        n = sum(v["asked"]["by_dataset"][d]["n"] for v in c0.values()); ni = sum(v["asked"]["by_dataset"][d]["identity"] for v in c0.values()); yy = sum(v["asked"]["by_dataset"][d]["yes"] for v in c0.values()); yi = sum(v["asked"]["by_dataset"][d]["yes_identity"] for v in c0.values())
        rows.append([d, n, ni, pc(ni / n if n else np.nan), pc(yy / n if n else np.nan), pc(yi / ni if ni else np.nan), int(cd[i])])
    rows.append(["**all**", n_ask, n_id, pc(n_id / n_ask), pc(y_all / n_ask), pc(y_id / n_id), int(tc)])
    T.append("### CR0 (c): the asked pairs (pooled over the 12 states)\n" + tab(["dataset", "asked", "identity pairs", "identity %", "yes % (all asked)", "yes % among identity pairs", "(c) merges"], rows))
    # sweep
    sw = {}
    for view in ("mem", "dino", "union"):
        for k in (10, 20, 40, 80):
            key = f"{view}_{k}"; a_ds = sum(np.array(v["sweep"][key]["a_by_dataset"]) for v in c0.values())
            ft = sum(np.array(v["sweep"][key]["frag_tot"]) for v in c0.values()); fc = sum(np.array(v["sweep"][key]["frag_cov"]) for v in c0.values())
            sw[key] = dict(recall_pooled=float(1 - a_ds.sum() / Ns), recall_macro_13=float(np.mean((1 - a_ds / np.where(Nd > 0, Nd, 1))[Nd > 0])), seastar_recall=float(1 - a_ds[sea] / Nd[sea]), fragment_recall=float(fc.sum() / ft.sum()),
                           pairs_mean=float(np.mean([v["sweep"][key]["n_pairs"] for v in c0.values()])), dropped_mean=float(np.mean([v["sweep"][key]["n_dropped"] for v in c0.values()])), recall_by_dataset={d: float(1 - a_ds[i] / Nd[i]) if Nd[i] else None for i, d in enumerate(dsn)})
    R["CR0"]["sweep"] = sw
    rows = [[view, k, f'{sw[f"{view}_{k}"]["pairs_mean"]:.0f}', f'{sw[f"{view}_{k}"]["dropped_mean"]:.0f}', pc(sw[f"{view}_{k}"]["recall_pooled"]), pc(sw[f"{view}_{k}"]["recall_macro_13"]), pc(sw[f"{view}_{k}"]["seastar_recall"]), pc(sw[f"{view}_{k}"]["fragment_recall"])] for view in ("mem", "dino", "union") for k in (10, 20, 40, 80)]
    T.append("### CR0 k-sweep: recall of N (1 − (a)/N; implied pairs dropped), pooled over the 12 states\n" + tab(["view", "k", "pairs (mean/state)", "of which dropped as implied", "recall % pooled", "recall % macro (13 datasets)", "SeaStar recall %", "fragment-level recall % (E0.1 style)"], rows))
    rows = []
    for st in STATES:
        if st not in c0: continue
        v = c0[st]; N = v["N"]; r = lambda key: 1 - sum(v["sweep"][key]["a_by_dataset"]) / N
        rows.append([st[0], st[1]] + [pc(r(f"{vw}_{k}")) for vw in ("mem", "dino", "union") for k in (20, 80)] + [f'{100 * (r("union_80") - r("union_20")):+.1f}'])
    T.append("### CR0 k-sweep per state: recall % at k = 20 and k = 80\n" + tab(["seed", "epoch", "mem 20", "mem 80", "dino 20", "dino 80", "union 20", "union 80", "union gain 80 vs 20 (pp)"], rows))
    gain = sw["union_80"]["recall_pooled"] - sw["union_20"]["recall_pooled"]; a_share = ta / Ns
    R["CR0"]["R0"] = dict(a_share=float(a_share), a_ge_40=bool(a_share >= 0.40), gain_k80_over_k20_pp=float(100 * gain), gain_ge_10pp=bool(gain >= 0.10),
                          verdict="BINDING" if (a_share >= 0.40 and gain >= 0.10) else "VIEW-LIMITED" if a_share >= 0.40 else "NOT BINDING")
    d_ = [dict(pairs=v["sweep"]["union_20"]["n_pairs"], dropped=v["sweep"]["union_20"]["n_dropped"], idp=v["sweep"]["union_20"]["identity_pairs"], idp_dropped=v["sweep"]["union_20"]["identity_pairs_dropped"]) for v in c0.values()]
    R["CR0"]["drop_union20_mean"] = {k: float(np.mean([x[k] for x in d_])) for k in d_[0]}; R["CR0"]["asked_not_in_union_total"] = int(sum(v["asked_not_in_nondropped_union"] for v in c0.values()))

# ---------------------------------------------------------------- CR1
c1 = {st: ld("cr1", *st) for st in STATES}; c1 = {k: v for k, v in c1.items() if v}
if len(c1):
    dsn1 = list(next(iter(c1.values()))["N_by_dataset"].keys()); sea1 = dsn1.index(SEA)
    rows = []
    for st in STATES:
        if st not in c1: continue
        v = c1[st]; p = v["pairs"]; rows.append([st[0], st[1], p["n_pairs"], p["n_ml"], p["n_cl"], p["images"], v["cv"]["chosen_lambda"], " / ".join(f'{x:.3f}' for x in v["cv"]["bce"].values()), f'{v["auc_oof_overall"]:.4f}', f'{v["auc_raw_overall"]["cos_bank"]:.4f}', f'{v["auc_raw_overall"]["cos_dino"]:.4f}'])
    T.append("### CR1 training pairs, weight decay and held-out AUC per state (5-fold OOF at the chosen λ; CV BCE for λ = 1e-5 / 1e-4 / 1e-3 / 1e-2)\n" + tab(["seed", "epoch", "pairs", "ML", "CL", "images", "λ", "CV BCE", "AUC learned (OOF)", "AUC cos bank", "AUC cos DINOv2"], rows))
    sp = collections.defaultdict(lambda: collections.defaultdict(list))
    for v in c1.values():
        for kind in ("learned_oof", "cos_bank", "cos_dino"):
            for s_, x in v["auc_by_species"][kind].items(): sp[s_][kind].append(x["auc"]); sp[s_]["n"].append(x["n"])
    rows = [[s_, len(d["n"]), int(np.mean(d["n"])), f4(np.mean(d["learned_oof"])), f4(np.mean(d["cos_bank"])), f4(np.mean(d["cos_dino"]))] for s_, d in sorted(sp.items())]
    R["CR1"] = dict(auc_by_species={s_: dict(states=len(d["n"]), pairs_mean=float(np.mean(d["n"])), learned=float(np.mean(d["learned_oof"])), cos_bank=float(np.mean(d["cos_bank"])), cos_dino=float(np.mean(d["cos_dino"]))) for s_, d in sp.items()})
    T.append("### CR1 held-out AUC per species (mean over the states in which the species has >= 20 pairs of both classes)\n" + tab(["species", "states", "pairs (mean)", "learned (OOF)", "cos bank", "cos DINOv2"], rows))
    arms = ("current", "CR1-R", "CR1-A", "learned_10", "learned_20", "mem_20", "dino_20"); verdicts = {}
    rows = []
    for st in STATES:
        if st not in c1: continue
        v = c1[st]; N = v["N"]; Nsea = v["N_by_dataset"][SEA]
        sr = lambda arm: (1 - v["arms"][arm]["a_by_dataset"][sea1] / Nsea) if Nsea else 1.0
        rows.append([st[0], st[1]] + [pc(v["arms"][a_]["recall"]) for a_ in arms] + [pc(sr("current")), pc(sr("CR1-R")), pc(sr("CR1-A"))])
    T.append("### CR1 union recall of N (%, implied pairs dropped) per state, and SeaStar recall\n" + tab(["seed", "epoch"] + list(arms) + ["SeaStar current", "SeaStar CR1-R", "SeaStar CR1-A"], rows))
    for arm in ("CR1-R", "CR1-A"):
        n1 = n2 = 0; gains = []
        for st, v in c1.items():
            N = v["N"]; Nsea = v["N_by_dataset"][SEA]; g_ = v["arms"][arm]["recall"] - v["arms"]["current"]["recall"]; gains.append(g_)
            rs = lambda a_: (1 - v["arms"][a_]["a_by_dataset"][sea1] / Nsea) if Nsea else 1.0
            n1 += g_ >= 0.10; n2 += rs(arm) >= rs("current") - 1e-12
        verdicts[arm] = dict(states=len(c1), states_gain_ge_10pp=int(n1), states_seastar_ok=int(n2), mean_gain_pp=float(100 * np.mean(gains)), min_gain_pp=float(100 * np.min(gains)), max_gain_pp=float(100 * np.max(gains)),
                             ALIVE=bool(n1 >= 10 and n2 >= 10 and len(c1) == 12), current_recall_mean=float(np.mean([v["arms"]["current"]["recall"] for v in c1.values()])), arm_recall_mean=float(np.mean([v["arms"][arm]["recall"] for v in c1.values()])),
                             headroom_pp_mean=float(100 * (1 - np.mean([v["arms"]["current"]["recall"] for v in c1.values()]))))
    R["CR1"]["verdicts"] = verdicts
    R["CR1"]["recall_mean_by_arm"] = {a_: float(np.mean([v["arms"][a_]["recall"] for v in c1.values()])) for a_ in arms}

# ---------------------------------------------------------------- CR2 / CR3 (closure arms, K1 rule)
c2 = {st: ld("cr23", *st) for st in STATES}; c2 = {k: v for k, v in c2.items() if v}
if c2:
    R["sim_checks"] = {f"s{s}_ep{e}": v["checks"] for (s, e), v in c2.items()}
    D = c2
    def family(arm, ctrl="control"):
        cs = sum(v["arms"][ctrl]["seastar_questions"] for v in D.values()); cn = sum(v["arms"][ctrl]["n_questions"] for v in D.values())
        n_ok = n_beat = 0; rows = []
        for (s, e), v in sorted(D.items()):
            c, x = v["arms"][ctrl], v["arms"][arm]; ok = x["macro_pair_recovery"] >= 1.05 * c["macro_pair_recovery"]; beat = x["macro_pair_recovery"] > c["macro_pair_recovery"]; n_ok += ok; n_beat += beat
            rows.append([s, e, f4(c["macro_pair_recovery"]), f4(x["macro_pair_recovery"]), f'{x["macro_pair_recovery"] / c["macro_pair_recovery"]:.3f}', ok, c["merges_recovered"], x["merges_recovered"], c["wrong_joins"], x["wrong_joins"], c["seastar_questions"], x["seastar_questions"], f'{c["same"]} / {x["same"]}'])
        xs = sum(v["arms"][arm]["seastar_questions"] for v in D.values()); xn = sum(v["arms"][arm]["n_questions"] for v in D.values()); shr_c, shr_x = cs / cn, xs / xn; guard = shr_x >= 0.8 * shr_c
        mean = lambda a_, k_: float(np.mean([v["arms"][a_][k_] for v in D.values()]))
        out = dict(states=len(D), states_ge_1p05=int(n_ok), states_beat_control=int(n_beat), seastar_share_control=shr_c, seastar_share_arm=shr_x, seastar_ratio=shr_x / shr_c, guard=bool(guard), ALIVE=bool(n_ok >= 10 and guard and len(D) == 12),
                   macro_pair_recovery_mean=dict(control=mean(ctrl, "macro_pair_recovery"), arm=mean(arm, "macro_pair_recovery")), merges_recovered_mean=dict(control=mean(ctrl, "merges_recovered"), arm=mean(arm, "merges_recovered")),
                   wrong_joins_mean=dict(control=mean(ctrl, "wrong_joins"), arm=mean(arm, "wrong_joins")), merges_recovered_states_arm_ge_control=int(sum(v["arms"][arm]["merges_recovered"] >= v["arms"][ctrl]["merges_recovered"] for v in D.values())))
        T.append(f"### {arm} vs {ctrl} (macro pair recovery per state)\n" + tab(["seed", "epoch", "control", arm, "ratio", ">= 1.05", "merges ctrl", f"merges {arm}", "wrong joins ctrl", f"wrong joins {arm}", "SeaStar q ctrl", f"SeaStar q {arm}", "same-answers ctrl / arm"], rows) +
                 f"\nStates with ratio >= 1.05: **{n_ok} of {len(D)}**; states with arm > control: {n_beat}. SeaStar share of questions (pooled): control {shr_c:.4f}, {arm} {shr_x:.4f}, ratio {shr_x / shr_c:.3f} (needs >= 0.80): **{'pass' if guard else 'fail'}**.\n")
        return out
    R["CR2"] = family("cr2"); R["CR3"] = family("cr3"); R["K1_SW_reference"] = family("sw")
    dsn2 = sorted(next(iter(D.values()))["arms"]["control"]["per_dataset"].keys()); rows = []
    for d in dsn2:
        r = [d]
        for a_ in ("control", "cr2", "cr3"):
            vals = [v["arms"][a_]["per_dataset"][d]["pair_recovery"] for v in D.values()]; r.append(f4(float(np.nanmean(vals))) if not np.all(np.isnan(vals)) else "—")
        for a_ in ("control", "cr2", "cr3"): r.append(f"{np.mean([v['arms'][a_]['questions_by_dataset'].get(d, 0) for v in D.values()]):.1f}")
        for a_ in ("control", "cr2", "cr3"): r.append(f"{np.mean([v['arms'][a_]['per_dataset'][d]['merges_recovered'] for v in D.values()]):.1f}")
        rows.append(r)
    T.append("### CR2 and CR3 per dataset (mean over the 12 states): pair recovery, questions per state, merges recovered per state\n" + tab(["dataset"] + [f"rec {a_}" for a_ in ("control", "cr2", "cr3")] + [f"q {a_}" for a_ in ("control", "cr2", "cr3")] + [f"merges {a_}" for a_ in ("control", "cr2", "cr3")], rows))
cpu = [v["cpu_seconds"] for pat in ("g0", "cr0", "cr1", "cr23") for v in [ld(pat, *st) for st in STATES] if v]
R["cpu_seconds_sum_of_process_totals"] = {pat: float(sum(v["cpu_seconds"] for st in STATES for v in [ld(pat, *st)] if v and "cpu_seconds" in v)) for pat in ("g0", "cr0", "cr1", "cr23")}
json.dump(R, open(f"{OUT}/cr_result.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)); open(f"{OUT}/report_tables.md", "w").write("\n".join(T)); print(json.dumps({k: v for k, v in R.items() if k in ("CR0", "CR1", "CR2", "CR3")}, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:3000])
