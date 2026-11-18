"""Phase R: reports/phaseR.md + reports/phaseR_tables.md from r_result.json (all numbers), the gate jsons, labelq.json, r1.json, copy_log.csv, the scheduler state and the hand-kept files
PR/estimate.txt, PR/deviations.txt (one deviation per line, appended while the phase runs), reports/phaseR_static.md (Not measured / Reproduce).
usage: build_report.py [--interim]     --interim: only the INTERIM table (n = 1, descriptive) -> reports/phaseR.md (written when every seed-0 run has finished); the final build replaces the file."""
import argparse, csv, json, os, subprocess
import numpy as np
PR = os.environ.get("PHASER_ROOT", "/bhallukah/dd25007/phaseR"); REPO = "/storage/dd25007/AAS-ideas-r"; G = f"{PR}/gates"
TURT = ["AmvrakikosTurtles", "ReunionTurtles", "SouthernProvinceTurtles", "ZakynthosTurtles"]
NAME = {"C0": "C0", "Q30": "Q30", "SKY256": "SKY-256", "SKYSQ": "SKY-SQ", "C0CUT": "C0-cut30", "C0SQ": "C0-SQ", "Q30SQ": "Q30-SQ", "Q45": "Q45", "FRONT30": "FRONT30", "GSUP": "G-sup run (SKY-256 s0 rerun)"}
ORDER = ["C0", "C0CUT", "Q30", "Q45", "FRONT30", "SKY256", "C0SQ", "Q30SQ", "SKYSQ"]


def f(x, n=2): return "-" if x is None else f"{x:.{n}f}"
def sg(x, n=2): return "-" if x is None else f"{x:+.{n}f}"
def jl(p): return json.load(open(p)) if os.path.exists(p) else None


def interim(R, w):
    w("# Phase R: INTERIM table (n = 1, train-seed 0, descriptive; no test, no reading)\n")
    w("Generated when every seed-0 run had finished; the runs continue (seeds 1-3). Macro / micro mAP x100, epoch-49 block, all closed queries.\n")
    w("| arm | macro | micro | pairs used | N_s (cap) | merge questions | cut | attempts | compute h |"); w("|---|---|---|---|---|---|---|---|---|")
    for arm in ORDER + ["GSUP"]:
        r = R["runs"][arm].get("0")
        if r is None: w(f"| {NAME[arm]} | not finished | | | | | | | |"); continue
        cap = R["N_s_sq"].get("0") if arm in ("C0SQ", "Q30SQ") else (R["N_s"]["0"] if arm in ("C0", "Q30", "C0CUT", "Q45", "FRONT30") else None)
        w(f"| {NAME[arm]} | {r['macro']:.3f} | {r['micro']:.3f} | {r.get('pairs') or '-'} | {cap or '-'} | {r.get('merge_questions', 0)} | {r.get('cut') or '-'} | {r.get('attempts') or '-'} | {f(r.get('compute_hours'), 1)} |")
    w("\nC0, Q30 (Phase W / Phase Q figures) and the SKY-256 seed-0 row (the existing 63.06 run) are the comparators; every other row is a Phase R run at train-seed 0.\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interim", action="store_true"); a = ap.parse_args()
    R = json.load(open(f"{PR}/r_result{'_interim' if a.interim else ''}.json")); L = []; w = L.append
    if a.interim:
        interim(R, w); open(f"{REPO}/reports/phaseR.md", "w").write("\n".join(L)); print("-> interim"); return
    T = []; t_ = T.append
    hashchk = subprocess.run("sha256sum -c reports/phaseR_prereg.sha256.txt reports/phaseR_prereg_addendum1.sha256.txt", shell=True, cwd=REPO, capture_output=True, text=True).stdout.strip().replace("\n", "; ")
    tree = open(f"{PR}/tree.txt").read().strip().splitlines()
    w("# Phase R: the cut control at L0, the ceiling in both input recipes, and two budget tunings of Q30\n")
    w(f"Branch `r-recipe` (from `q-confirm` 6a6381f), dev tree `/storage/dd25007/AAS-ideas-r`, frozen run tree `/storage/dd25007/AAS-ideas-r-run` (trees used, see below). Numbers: `{PR}/r_result.json` (`tools/partner_r/collect.py`); long tables: `reports/phaseR_tables.md`. Prereg `reports/phaseR_prereg.md` (+ addendum 1), hashed before the first gate; `sha256sum -c` re-run when this report was generated: **{hashchk}**.\n")
    if not all(R["complete"].values()):
        w(f"**INCOMPLETE: {[k for k, v in R['complete'].items() if not v]} are not all available ({R.get('notes')}). Readings that need them were not evaluated.**\n")
    rd = R["readings"]; t = R["tests"]; M = R["macro"]; runs = R["runs"]
    w("## Verdicts (rules applied mechanically; macro mAP x100, epoch-49 block, all closed queries; exact two-sided permutation test over C(8,4) = 70 splits, minimum p 0.0286)\n")
    q = rd.get("QUESTIONS-NOT-CUT-L0")
    if q: w(f"- **QUESTIONS-NOT-CUT-L0: {q['verdict']}.** Q30 - C0-cut30 = **{q['diff']:+.3f}** pp (bar +0.80), exact p = **{q['p']:.4f}** (bar 0.0286), Hedges g = {q['hedges_g']:.2f}; paired diffs per seed {' / '.join(f'{v:+.2f}' for v in q['paired_diffs'])}. Descriptive: C0-cut30 - C0 = {q['descriptive_C0CUT_minus_C0']['diff']:+.3f} (p = {q['descriptive_C0CUT_minus_C0']['p']:.4f}).")
    else: w("- QUESTIONS-NOT-CUT-L0: not evaluated (C0-cut30 incomplete).")
    q = rd.get("SQ-WIN")
    if q: w(f"- **SQ-WIN: {q['verdict']}.** Q30-SQ - C0-SQ = **{q['diff']:+.3f}** pp (bar +0.80), exact p = **{q['p']:.4f}**, g = {q['hedges_g']:.2f}; pairs <= N_s^sq for every seed: **{q['pairs_le_Nsq']}**; paired diffs {' / '.join(f'{v:+.2f}' for v in q['paired_diffs'])}.")
    else: w("- SQ-WIN: not evaluated (C0-SQ or Q30-SQ incomplete).")
    ce = R.get("ceiling", {})
    for rec, lab in (("256x128", "256x128"), ("sq224", "sq224")):
        c = ce.get(rec)
        if c: w(f"- **CEILING ({lab}, descriptive):** SKY mean {c['sky_mean']:.2f} (sd {c['sky_sd']:.2f}); C0{'-SQ' if rec == 'sq224' else ''} {c['c0_mean']:.2f} (gap {c['gap_c0']:.2f}), Q30{'-SQ' if rec == 'sq224' else ''} {c['q30_mean']:.2f} (gap {c['gap_q30']:.2f}); Q30 closes **{100 * c['share_closed']:.1f}%** of the C0-to-SKY gap.")
        else: w(f"- CEILING ({lab}): not evaluated (an arm is incomplete).")
    for arm in ("Q45", "FRONT30"):
        q = rd.get(arm)
        if q: w(f"- **{NAME[arm]}: {q['verdict']}.** {NAME[arm]} - Q30 = **{q['diff']:+.3f}** pp (ADOPT bar +0.80 with p = 0.0286 and pairs <= N_s; WORSE bar <= -0.5 with p < 0.05), p = **{q['p']:.4f}**, g = {q['hedges_g']:.2f}; pairs <= N_s on every seed: **{q['pairs_le_N']}**; paired diffs {' / '.join(f'{v:+.2f}' for v in q['paired_diffs'])}.")
        else: w(f"- {NAME[arm]}: not evaluated (arm incomplete).")
    if "BOTH-ADOPT" in rd: w(f"- Both Q45 and FRONT30 ADOPT: **{rd['BOTH-ADOPT']}**" + (" -> neither is adopted here (a combination is a later phase)." if rd["BOTH-ADOPT"] else "."))
    w("")
    for k, lab in (("C0CUT_vs_C0", "C0-cut30 vs C0"), ("Q30_vs_C0", "Q30 vs C0"), ("C0SQ_vs_C0", "C0-SQ vs C0 (the recipe effect)"), ("Q30SQ_vs_C0SQ", "Q30-SQ vs C0-SQ"), ("SKYSQ_vs_SKY256", "SKY-SQ vs SKY-256"), ("Q45_vs_C0", "Q45 vs C0"), ("FRONT30_vs_C0", "FRONT30 vs C0")):
        if k in t: w(f"- Descriptive, {lab}: {t[k]['diff']:+.3f} pp, p = {t[k]['p']:.4f}, g = {t[k]['hedges_g']:.2f}, {t[k]['paired_positive']}/4 paired seeds positive.")
    w("\nMeans (sd over the seeds): " + "; ".join(f"{NAME[a_]} {M[a_]['mean']:.3f} ({f(M[a_]['sd'])})" for a_ in ORDER if M.get(a_) and M[a_]["mean"] is not None) + ". SKY-256 = the existing 63.06 run (seed 0) + seeds 1-3 of this phase.\n")
    # ---- gates
    w("## Gates\n")
    for name, lab in (("g_off_c0", "G-off part 1 (C0 seed 0, new flags absent, to the end of epoch 0, vs Phase Q's G-tree run, the original C0 s0 log and P2b)"), ("g_off_q30", "G-off part 2 (Q30 seed 0 to the end of round 1, vs Phase W's saved round-1 list)"),
                      ("g_share", "G-share (`--merge-round-shares 0.25,0.25,0.25,0.25` vs the flag absent: round-1 list, all losses of epochs 0-10)"), ("g_sq", "G-sq (sq224 shapes and smokes)"), ("g_sky_smoke", "full-supervision smokes (resume and --save-state without a sampler)"), ("g_sup", "G-sup (full-length full-supervision run at seed 0 vs the saved 63.06 per-dataset metrics, bar 0.05 pp)")):
        g = jl(f"{G}/{name}.json")
        if g is None: w(f"- **{lab}: not run / no result.**"); continue
        extra = ""
        if name == "g_off_c0": extra = f" cycle-0 pairs {g['cycle0_pairs']['n_new']} (ordered list equal: {g['cycle0_pairs']['equal_ordered']}); 400 losses bitwise equal: {g['loss_trace']['all400_bitwise_equal']}; record fields differing vs Phase Q: {g['record_vs_PhaseQ_Gtree']['differing']}."
        if name == "g_off_q30": extra = f" round-1 list: {g['round1_list']['n_new']} vs {g['round1_list']['n_phaseW']} questions, all fields equal in order: {g['round1_list']['equal_all_fields_in_order']}; order_sha256 etc. equal: {g['merge_queries_line_equal']}."
        if name == "g_share": extra = f" derived list {g['derived_q_list']['merge_q_list'] if g.get('derived_q_list') else '-'}; round-1 list bytes equal: {g['round1_list_bytes_equal']}; all losses epochs 0-10 equal: {g['all_losses_epochs_0_10_equal']}; first 50 after round 1 equal: {g['first50_after_round1_equal']}."
        if name == "g_sq": extra = f" shapes: {g['shapes']}; smokes: " + "; ".join(f"{k}: {({kk: vv for kk, vv in g[k].items() if not isinstance(vv, bool) or not vv})}" for k in ("gsq_c0", "gsq_q30", "gsq_front"))
        if name == "g_sup": extra = f" max |diff| {g['max_abs_diff']:.4f} pp over 13 datasets; macro {g['macro_new']:.3f} vs saved {g['macro_ref']:.3f}."
        w(f"- **{lab}: {'PASS' if g.get('PASS') else 'FAIL'}.**{extra}")
    pk = jl(f"{G}/peaks.json")
    if pk: w(f"- Gate / smoke VRAM peaks (nvidia-smi, summed over the job's process tree, 5-s sampling), MiB: {pk}.")
    w(f"- Trees: {'; '.join(tree)}\n")
    # ---- per run
    w("## Per run\n")
    w("| arm | seed | macro | micro | pairs used | cap | merge questions | ConSam pairs | cycle-0 cut | attempts (1 = uninterrupted) | compute h (sum of attempts) | wall h | card(s) | VRAM peak MiB |"); w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ORDER + ["GSUP"]:
        for s, r in sorted(runs.get(arm, {}).items(), key=lambda x: int(x[0])):
            cap = R["N_s_sq"].get(s) if arm in ("C0SQ", "Q30SQ", "SKYSQ") and arm != "SKYSQ" else (R["N_s"].get(s) if arm in ("C0", "Q30", "C0CUT", "Q45", "FRONT30") else None)
            w(f"| {NAME[arm]} | {s} | {r['macro']:.3f} | {r['micro']:.3f} | {r.get('pairs') or '-'} | {cap or '-'} | {r.get('merge_questions', 0)} | {r.get('consam_pairs') if r.get('consam_pairs') is not None else '-'} | {r.get('cut') or '-'} | {r.get('attempts') or '-'} | {f(r.get('compute_hours'), 1)} | {f(r.get('wall_hours'), 1)} | {','.join(r.get('cards') or []) or '-'} | {r.get('vram_peak_mib') or '-'} |")
    w("\n(C0 / Q30 seeds 0-3: Phase Q's extraction of the E1 / Phase W logs; cards and VRAM peaks only where a `cmd.txt` / `vram.csv` exists. SKY-256 seed 0 = the existing run, no pairs: pool labels are the ground truth, so no human pairs are used by that skyline.)\n")
    # ---- tests
    w("## Tests (4 + 4; macro x100)\n"); w("| comparison | mean difference | permutation p (70 splits) | Hedges g | paired diffs per seed | positive |"); w("|---|---|---|---|---|---|")
    for k, v in t.items(): w(f"| {k.replace('_vs_', ' - ').replace('C0CUT', 'C0-cut30').replace('C0SQ', 'C0-SQ').replace('Q30SQ', 'Q30-SQ').replace('SKYSQ', 'SKY-SQ').replace('SKY256', 'SKY-256')} | {v['diff']:+.3f} | {v['p']:.4f} | {v['hedges_g']:.2f} | {' / '.join(f'{x:+.2f}' for x in v['paired_diffs'])} | {v['paired_positive']}/4 |")
    w("\nMDE at 80% power with 4 + 4 runs and sd about 0.4 is about 0.8 pp (the prompt's figure); the p = 0.0286 floor is reached only when every seed of one arm is above every seed of the other.\n")
    # ---- R1
    r1 = R.get("r1")
    if r1:
        w("## Macro mAP with the R1 removal set (219 queries, 100 closed; descriptive, recomputed from saved final-model features; C0 from Phase G2's table)\n"); w("| arm | macro, all closed queries (mean) | macro, R1 removed (mean) | difference | seeds |"); w("|---|---|---|---|---|")
        for arm in ORDER:
            xs = [v for k, v in r1.items() if k.rsplit("_s", 1)[0] == arm]
            if xs: w(f"| {NAME[arm]} | {np.mean([x['macro_all'] for x in xs]):.2f} | {np.mean([x['macro_noR1'] for x in xs]):.2f} | {np.mean([x['macro_noR1'] - x['macro_all'] for x in xs]):+.2f} | {len(xs)} |")
        w("\nThe SKY-256 seed 0 (existing run) has no saved features and Q30 / SKY rows count only the seeds with features; the comparisons above use all closed queries (the prompt's headline).\n")
    # ---- per dataset (short)
    pdm = R["per_dataset"]["mean"]; ds = sorted(pdm["C0"]); tv = R["turtles_vs_other"]
    w("## Per dataset: summary (mAP %, mean of the arm's seeds; full table in `reports/phaseR_tables.md`)\n"); w("| group | " + " | ".join(NAME[a_] for a_ in ORDER) + " |"); w("|---|" + "---|" * len(ORDER))
    w("| macro (13) | " + " | ".join(f(M[a_]["mean"]) if M.get(a_) and M[a_]["mean"] is not None else "-" for a_ in ORDER) + " |")
    w("| four turtle sets | " + " | ".join(f(tv[a_]["turtles"]) if a_ in tv else "-" for a_ in ORDER) + " |"); w("| other nine | " + " | ".join(f(tv[a_]["other9"]) if a_ in tv else "-" for a_ in ORDER) + " |"); w("")
    t_("# Phase R: long tables (generated by `tools/partner_r/build_report.py` from `r_result.json`)\n")
    t_("## Per dataset, mAP % (mean of the arm's seeds)\n"); t_("| dataset | " + " | ".join(NAME[a_] for a_ in ORDER) + " |"); t_("|---|" + "---|" * len(ORDER))
    for k in ds: t_(f"| {k}{' (turtle)' if k in TURT else ''} | " + " | ".join(f(pdm[a_][k]) if a_ in pdm else "-" for a_ in ORDER) + " |")
    t_("| **macro (13)** | " + " | ".join(f(M[a_]["mean"]) if M.get(a_) and M[a_]["mean"] is not None else "-" for a_ in ORDER) + " |")
    t_("| turtles (4) | " + " | ".join(f(tv[a_]["turtles"]) if a_ in tv else "-" for a_ in ORDER) + " |"); t_("| other 9 | " + " | ".join(f(tv[a_]["other9"]) if a_ in tv else "-" for a_ in ORDER) + " |"); t_("")
    for rec in ("256x128", "sq224"):
        c = ce.get(rec)
        if not c: continue
        t_(f"## Gap to the ceiling per dataset, {rec} (SKY mean; C0 / Q30 of the recipe)\n"); t_("| dataset | SKY | C0 | Q30 | SKY - C0 | SKY - Q30 | Q30 closes |"); t_("|---|---|---|---|---|---|---|")
        for k in ds:
            x = c["per_dataset"][k]; gp = x["sky"] - x["c0"]; t_(f"| {k}{' (turtle)' if k in TURT else ''} | {x['sky']:.2f} | {x['c0']:.2f} | {x['q30']:.2f} | {gp:+.2f} | {x['sky'] - x['q30']:+.2f} | {('%.0f%%' % (100 * (x['q30'] - x['c0']) / gp)) if abs(gp) > 0.5 else '(gap < 0.5)'} |")
        t_("")
    # ---- per round
    w("## Questions per round (pooled over the arm's seeds; \"same\" = answered same identity)\n"); w("| arm | round (epoch) | questions | same | same-rate | units merged away |"); w("|---|---|---|---|---|---|")
    for arm in ("Q30", "Q45", "FRONT30", "Q30SQ"):
        pr = R["per_round"].get(arm)
        if not pr: continue
        for x in pr: w(f"| {NAME[arm]} | {x['round']} ({x['epoch']}) | {x['questions']} | {x['same']} | {100 * x['same_rate']:.1f}% | {x['units_merged_away']} |")
        qq = sum(x["questions"] for x in pr); ss = sum(x["same"] for x in pr); mm = sum(x["units_merged_away"] for x in pr); w(f"| **{NAME[arm]}** | all | {qq} | {ss} | {100 * ss / qq:.1f}% | {mm} |")
    w("")
    # ---- label quality
    lq = jl(f"{PR}/labelq.json")
    if lq:
        EP = [0, 4, 9, 10, 14, 19, 20, 29, 30, 39, 40, 49]
        w("## Label quality per epoch (F0 Q5: T = same-identity image pairs sharing a label / all same-identity pairs; P = purity of the labels of size >= 2, by images; scope pool without the 596 byte-identical-file images; pooled; mean over the arm's seeds)\n")
        w("SKY-256 and SKY-SQ train on the ground-truth labels: **T = P = 1 by construction** (nothing is computed). C0 / Q30 rows are Phase Q's **seeds 4-7** (the seeds 0-3 comparators have no per-epoch label files): descriptive, other seeds. Epochs 9, 19, 29, 39 are the labels before the next AL cycle; epochs 10, 20, ... carry the new cycle's labels (and the merge round at 10-40). Per-epoch values for all 50 epochs: `r_result`-adjacent `labelq.json`.\n")
        groups = {}
        for k, v in lq.items(): groups.setdefault(k.rsplit("_s", 1)[0], []).append(v)
        w("| arm (runs) | measure | " + " | ".join(f"e{e}" for e in EP) + " |"); w("|---|---|" + "---|" * len(EP))
        for arm in ["Q:C0", "Q:Q30", "C0CUT", "Q45", "FRONT30", "C0SQ", "Q30SQ"]:
            if arm not in groups: continue
            nm = {"Q:C0": "C0 (seeds 4-7)", "Q:Q30": "Q30 (seeds 4-7)"}.get(arm, NAME.get(arm, arm))
            for m_, ml in (("pooled T", "T"), ("pooled P", "P")):
                w(f"| {nm} ({len(groups[arm])}) | {m_} | " + " | ".join(f"{np.mean([v['epochs'][str(e)]['pooled'][ml] for v in groups[arm]]):.3f}" for e in EP) + " |")
        gf = [k for k, v in lq.items() if not v["gate_pass"]]
        w(f"\nGate (cluster / singleton counts of every label file equal the run log's `Statistics for epoch` line): {'all PASS' if not gf else 'FAIL for ' + str(gf)}.\n")
    # ---- GPU hours etc
    w("## GPU-hours, retries, backups\n")
    est = open(f"{PR}/estimate.txt").read().strip() if os.path.exists(f"{PR}/estimate.txt") else "TODO (estimate file missing)"
    w(f"- Estimate stated after the smoke runs: {est}")
    arms27 = ("C0CUT", "SKY256", "SKYSQ", "C0SQ", "Q30SQ", "Q45", "FRONT30")
    ch = {arm: sum((r.get("compute_hours") or 0) for s, r in runs.get(arm, {}).items() if not (arm == "SKY256" and s == "0")) for arm in arms27}; gs = sum((r.get("compute_hours") or 0) for r in runs.get("GSUP", {}).values())
    w("- Actual compute (sum of attempt durations): " + ", ".join(f"{NAME[a_]} {ch[a_]:.1f} h" for a_ in arms27) + f", G-sup run {gs:.1f} h; total of the 27 arm runs **{sum(ch.values()):.1f} GPU-h** (+ G-sup {gs:.1f} h + gate and smoke runs, see `{G}`).")
    st = jl(f"{PR}/sched/state.json") or {"jobs": {}}
    rt = {f"{arm}_s{sd}": r.get("attempts") for arm in arms27 + ("GSUP",) for sd, r in runs.get(arm, {}).items() if not (arm == "SKY256" and sd == "0")}
    multi = {n: v for n, v in rt.items() if v and v > 1}
    w(f"- Retries (attempts > 1): {multi if multi else 'none'}; scheduler wrapper restarts without verdict: {({n: s['restarts'] for n, s in st['jobs'].items() if s.get('restarts')}) or 'none'}.")
    cp = f"{PR}/copy_log.csv"
    if os.path.exists(cp):
        rows = [r for r in csv.reader(open(cp)) if len(r) > 3]; tot = sum(int(r[2]) for r in rows if r[1] in ("COPIED", "PARTIAL"))
        w(f"- Backups to `/storage/dd25007/phaseR_ckpt/` (checkpoint_50, per-epoch label files, question lists, features; no resume files): {sum(1 for r in rows if r[1] == 'COPIED')} of {len(rows)} copies complete, **{tot:,} bytes**; skipped (< 50 GB free): {sum(1 for r in rows if r[1].startswith('SKIPPED'))}; partial: {sum(1 for r in rows if r[1] == 'PARTIAL')}.")
    w("\n## Deviations\n")
    dv = [l.strip() for l in open(f"{PR}/deviations.txt")] if os.path.exists(f"{PR}/deviations.txt") else []
    for i, l in enumerate([x for x in dv if x], 1): w(f"{i}. {l}")
    if not dv: w("(none recorded)")
    st_ = open(f"{REPO}/reports/phaseR_static.md").read() if os.path.exists(f"{REPO}/reports/phaseR_static.md") else "## Not measured, and why\n\nTODO\n"
    w("\n" + st_)
    open(f"{REPO}/reports/phaseR.md", "w").write("\n".join(L)); open(f"{REPO}/reports/phaseR_tables.md", "w").write("\n".join(T)); print("-> reports/phaseR.md, reports/phaseR_tables.md")


if __name__ == "__main__": main()
