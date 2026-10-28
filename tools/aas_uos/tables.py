"""markdown tables for reports/aas_uos_check.md from /bhallukah/dd25007/aas_uos/*.json"""
import json
O = "/bhallukah/dd25007/aas_uos"
E = (10, 20, 30, 40)
C = {e: json.load(open(f"{O}/c0_e{e}.json")) for e in E}
M = {int(k): v for k, v in json.load(open(f"{O}/M_FU_s0_cover.json")).items()}
def row(*c): print("| " + " | ".join(str(x) for x in c) + " |")
def hdr(*c): row(*c); row(*["---"] * len(c))
pc = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"

print("### T1 regions and left-out clusters (recomputed state; logged = the run's own [record])"); hdr("epoch", "regions (recomp / logged)", "images in regions (recomp / logged)", "DBSCAN clusters", "DBSCAN left out of every region (singletons + size>=2)", "FINCH clusters", "FINCH left out", "images left out", "medoid is a DBSCAN singleton")
for e in E:
    d = C[e]; a, b = d["dbscan_clusters"], d["finch_clusters"]
    row(e, f'{d["recomputed"]["n_regions"]} / {d["logged"]["n_regions"]}', f'{d["images_in_regions"]} / {d["logged"]["images_covered"]}', a["total"], f'{a["left_out"]} ({a["left_out_singletons"]} + {a["left_out_size_ge2"]})', b["total"], f'{b["left_out"]} ({b["left_out_singletons"]} + {b["left_out_size_ge2"]})', d["images_left_out"] if "images_left_out" in d else a["images_left_out"], f'{d["medoids"]["medoid_in_dbscan_singleton"]} of {d["medoids"]["n"]}')
print("\n### T2 U_os construction (recomputed)"); hdr("epoch", "regions", "candidate pairs (5 per region)", "self-pairs", "'correct' partner", "'shifted' partner", "kept after s_min = 0.3 (self / correct / shifted)", "intended (no shift) kept", "unique non-self pairs", "GT-same in kept (self + non-self)", "logged size of U_os (pos+neg)")
for e in E:
    u = C[e]["U_os"]; k = u["by_kind"]
    row(e, u["n_regions"], u["candidates_before_threshold"], k["self"], k["correct"], k["shifted"], f'{u["kept_after_threshold"]} ({k["self_pass"]} / {k["correct_pass"]} / {k["shifted_pass"]})', u["intended_pass_threshold"], u["unique_unordered_nonself"], f'{u["gt_same"]} ({u["self_pairs"]} + {u["gt_same_nonself"]})', sum(C[e]["logged"]["os"]))
print("\n### T3 pools and asked pairs"); hdr("epoch", "logged size of U_us (same share)", "recomp size of U_us (same share)", "logged size of U_os (same share)", "recomp size of U_os (same share)", "U_us entries with p>0 and sim<s_min (recomp)", "budget n", "entries with p>0 (recomp)", "asked this cycle (exact)", "of which self-pairs (exact)", "ML / CL asked (exact)")
for e in E:
    d = C[e]; L = d["logged"]; us, os_ = d["U_us"], d["U_os"]
    row(e, f'{sum(L["us"])} ({pc(L["us"][0], sum(L["us"]))})', f'{us["size"]} ({pc(us["gt_same"], us["size"])})', f'{sum(L["os"])} ({pc(L["os"][0], sum(L["os"]))})', f'{os_["kept_after_threshold"]} ({pc(os_["gt_same"], os_["kept_after_threshold"])})',
        f'{us["p_positive_with_sim_below_smin"]} of {us["p_positive"]} ({pc(us["p_positive_with_sim_below_smin"], us["p_positive"])})', 42289, d["sampling"]["nonzero_probs"], d["actual_asked"]["n"], f'{d["actual_asked"]["self_pairs"]} ({pc(d["actual_asked"]["self_pairs"], d["actual_asked"]["n"])})', f'{d["actual_asked"]["ml"]} / {d["actual_asked"]["cl"]}')
print("\n### T4 reproduced draw (recomputed pool, first-draw origin)"); hdr("epoch", "asked from U_os (same share)", "asked from U_us (same share)", "U_os share of asked", "asked-set overlap with the run's actual pairs (both / actual / reproduced)")
for e in E:
    d = C[e]; o = d["reproduced_asked_by_first_draw_origin"]; ov = d["asked_overlap"]; n = d["reproduced_asked"]["n"]
    row(e, f'{o["U_os"]["n"]} ({pc(o["U_os"]["same"], o["U_os"]["n"])})', f'{o["U_us"]["n"]} ({pc(o["U_us"]["same"], o["U_us"]["n"])})', pc(o["U_os"]["n"], n), f'{ov["both"]} / {ov["actual"]} / {ov["reproduced"]}')
print("\n### T5 coverage of the needed merges (D1 fragments) at the start of the cycle ('before' = constraints up to the previous cycle)")
hdr("epoch", "units", "needed merges (fragments)", "fragments covered by >=1 U_os pair", "by U_us", "by U_os or U_us", "fragment-partner pairs covered by U_os / all", "merges U_os delivers if answered per GT", "fragments that cannot be in U_os by construction (no medoid in the fragment unit, or in any partner)", "fragment unit in no region", "all partners in no region", "either")
for e in E:
    c = C[e]["coverage"]["before"]; n = c["needed_merges"]
    row(e, c["units_total"], n, f'{c["covered_by_U_os"]} ({pc(c["covered_by_U_os"], n)})', f'{c["covered_by_U_us"]} ({pc(c["covered_by_U_us"], n)})', f'{c["covered_by_U_os+U_us"]} ({pc(c["covered_by_U_os+U_us"], n)})',
        f'{c["fragment_partner_pairs_covered_by_U_os"]} / {c["fragment_partner_pairs"]}', f'{c["merges_deliverable_by_U_os"]} (U_us: {c["merges_deliverable_by_U_us"]})', f'{c["cannot_be_in_U_os_by_construction"]} ({pc(c["cannot_be_in_U_os_by_construction"], n)})',
        f'{c["fragment_unit_outside_all_regions"]} ({pc(c["fragment_unit_outside_all_regions"], n)})', f'{c["all_partner_units_outside_all_regions"]} ({pc(c["all_partner_units_outside_all_regions"], n)})', f'{c["fragment_or_all_partners_outside"]} ({pc(c["fragment_or_all_partners_outside"], n)})')
print("\n### T6 side by side: C0 U_os (state 'after' = after the cycle's answers, the state the M_FU merge step sees) vs M_FU's 1,250 merge questions (its own state)")
hdr("epoch", "C0 needed merges (before / after)", "C0 U_os pairs", "C0 fragments covered by U_os (before / after)", "C0 U_os merges deliverable (before / after)", "M_FU needed merges at merge step", "M_FU questions (same)", "M_FU fragments covered", "M_FU fragments covered with a 'same' answer", "M_FU merges delivered")
for e in E:
    c = C[e]["coverage"]; m = M[e]
    row(e, f'{c["before"]["needed_merges"]} / {c["after"]["needed_merges"]}', C[e]["U_os"]["kept_after_threshold"], f'{c["before"]["covered_by_U_os"]} / {c["after"]["covered_by_U_os"]}', f'{c["before"]["merges_deliverable_by_U_os"]} / {c["after"]["merges_deliverable_by_U_os"]}',
        m["needed_merges"], f'{m["questions"]} ({m["questions_same"]})', f'{m["fragments_covered"]} ({pc(m["fragments_covered"], m["needed_merges"])})', m["fragments_covered_with_same_answer"], m["merges_deliverable"])
