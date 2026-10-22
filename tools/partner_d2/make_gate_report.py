"""Builds reports/phaseD2_1_gate.md from the JSON/logs under /bhallukah/dd25007/phaseD2/."""
import json, re, os, subprocess, datetime
import numpy as np
P2 = "/bhallukah/dd25007/phaseD2"; REPO = "/storage/dd25007/AAS-ideas"
J = lambda n: json.load(open(f"{P2}/out/{n}.json"))
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True, cwd=REPO).stdout.strip()
g1, g2, g3, g3b, pre, rep0, rep1 = J("gate1_compare"), J("gate2_check"), J("gate3_offline"), J("gate3_offline_before_medoid_fix"), J("c5fix_prefix_test"), J("gate2_replay_before_fix"), J("gate2_replay_after_fix")
out = []; w = lambda s="": out.append(s)
def md(h, rows): return "| " + " | ".join(h) + " |\n|" + "|".join("---" for _ in h) + "|\n" + "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows) + "\n"
def ts(s): return datetime.datetime.fromisoformat(s)
# ---------- timing from the gate-2 log
L = open(f"{P2}/gates/g2_morc_s0/attempt_0.log", errors="replace").read().splitlines()
tl = lambda pat: [(ts(l[:19]), l) for l in L if re.search(pat, l)]
ends = [t for t, _ in tl(r"Epoch: \[\d+\]\[400/400\]")]
plain = np.mean([(ends[i] - ends[i - 1]).total_seconds() for i in range(2, 10)]) / 60             # epochs 2..9: no AL, no eval
launch = ts(open(f"{P2}/gates/g2_morc_s0/wrapper.log").readline().split()[1][:19])
cyc0 = tl(r"#Constraints")[0][0]; startup = (cyc0 - launch).total_seconds() / 60
fin9 = tl(r"Finished epoch   9")[0][0]; ev = (fin9 - ends[9]).total_seconds() / 60
sel10 = (tl(r"#Constraints")[1][0] - tl(r"Create pseudo labels")[10][0]).total_seconds() / 60
final_eval_min = 8.0
per_seed_h = (startup + 50 * plain + 4 * sel10 + 5 * ev + final_eval_min) / 60
wall = lambda g: (ts(open(f"{P2}/gates/{g}/wrapper.log").read().strip().splitlines()[-1].split()[1][:19]) - ts(open(f"{P2}/gates/{g}/wrapper.log").readline().split()[1][:19])).total_seconds() / 3600
w1, w2 = wall("g1_flagoff"), wall("g2_morc_s0"); smoke = 26.5 / 60
spent = w1 + w2 + smoke
ml_new = g2["merge"][0]
w("# Phase D2.1: bounded-oracle merge arm (M_orc): implementation and gates\n")
w("**Status: gate 1 PASS, gate 3 PASS, gate 2 PASS EXCEPT one validity check (1 of 1,250 merge questions was cross-dataset). I fixed that in the code and verified the property offline, but the fixed code has not been through a real run. The conditional 4-seed launch condition ('gates 1, 2 and 3 all pass') is therefore not met and I did NOT launch. Nothing is running. Launching is one command (below) once you accept the offline verification, or after a ~3.8 GPU-h re-gate.**\n")
w("## Provenance\n")
w(f"- Branch `d2-merge-bound` from `d97cf11`; commits `8855d2c` (implementation), `1cff41e` (scripts; also adds the untracked `reports/phaseA_facts.md`, `reports/phaseB_species.md` as you asked), `594d2bc` (medoid fix). Gates 1 and 2 ran at `8855d2c` plus the then-uncommitted `ask(cand_units=)` replay option (a parameter used only offline); the medoid fix came after them. `.gitignore` untouched and uncommitted.")
w("- Heavy outputs under `/bhallukah/dd25007/phaseD2/` (`gates/`, `out/`, `logs/`). GPUs: 0, 1, 3 (16 GiB gate checked at launch, slot lock via `scripts/run_resumable.sh` → `gpu_guard.sh`, `BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks`); no beca-al card used (beca-al processes were on 2, 5, 7 when I looked).")
w(f"- GPU-h of this phase: smoke test {smoke:.2f} h (stopped by me after its merge step), gate 1 {w1:.2f} h, gate 2 {w2:.2f} h = **{spent:.2f} GPU-h** (wall-clock of each job, one card each). This is above the original 8 GPU-h cap and within the **10 GPU-h cap you approved when I asked**; gates 1 and 2 had to run to epoch 10 on a node where an epoch takes ~19 min.")
w("- `scripts/test_gpu_locks.py` cannot run on this node (it creates `/scratch/dd25007/...`, which does not exist here; pre-existing, not touched). `python train_al.py --help` works and lists the new flags.\n")
w("## Design as implemented (pre-registered; unchanged)\n")
w("""All behind new flags, default off (`--merge-queries off|oracle20`, `--merge-q-per-cycle 1250`, `--merge-cycles 1,2,3,4`, `--consam-cycle0-cut 5000`, `--human-pair-cap N`); with them off the code paths are no-ops (gate 1).

| piece | where |
|---|---|
| flags, arg checks (ConSam only; exclusive with `--al-cycle-cap(s)`, `--full-supervision`, `--oracle-merge`) | `train_al.py:1115-1127`, `infra/merge_oracle.py:44-61` (`check_args`), called at `train_al.py:218` |
| merge epochs = `al_offset + k * eval_step` for k in `--merge-cycles` (10, 20, 30, 40) | `infra/merge_oracle.py:28-36` |
| hard pair cap: ConSam's per-cycle budget = `min(budget, cap - consumed - merge questions still to come)` | `infra/merge_oracle.py:64-82` (`limit_budget`), applied before `sampler.select` at `train_al.py:439` |
| ConSam bookkeeping of its production order (no behaviour change) | `spcl/sampling/consistency.py:57, 410` |
| cycle-0 cut: drop the last 5,000 pairs ConSam produced, in production order, from the ML/CL lists and from the selected set | `infra/merge_oracle.py:85-107` (`cut_last`), applied right after `select` at `train_al.py:448-450` |
| merge step: after the cycle's ConSam answers and the NP3 re-clustering, units = pseudo-labels (singletons included) on the memory bank; 20 nearest same-dataset units per unit by centroid cosine; ORACLE order (candidates sharing a GT identity first, centroid order inside, then every other same-dataset pair); medoid of each unit (inside the unit's majority dataset); query loop = `sim_d3.simulate`'s loop with transitive closure (implied pairs skipped / merged for free, not counted) | `infra/merge_oracle.py:122-241` (`unit_geometry`, `ask`), called at `train_al.py:727-734` |
| answers appended to the sampler's ML/CL lists and selected set (so ConSam's later cycles see them), then `constrained_clustering` re-run on the same pre-NP3 labels with the extended lists | `infra/merge_oracle.py:244-248` (`add_answers`), `train_al.py:736-745` |
| per-cycle record: asked, same / different, per dataset, units before / after, `consumed_total`, `_pairs_sha` of ML and CL; printed as a second `[record]` line with `"stage": "after_merge"` and written into `run_record.json` | `infra/merge_oracle.py:251-269` (`update_record`), `train_al.py:750`; `[merge-queries]` line at `train_al.py:749` |
| resume refuses a mismatched merge configuration | `infra/resume.py:38` |

No random number generator is used by any of this code.
""")
w("## The C5fix budget mechanism (equal-budget choice)\n")
w("C5fix (`C5fix_consam_c4fixbudget`, log args) capped ConSam with `--al-cycle-caps 40251,9778,6263,3740,2454`: `train_al.py:430-437` sets `sampler.n = min(sampler._base_n, caps[k])` before `select`, and ConSam then draws `min(n, #pairs with non-zero probability)` pairs by weighted sampling without replacement (`spcl/sampling/consistency.py:396`, `np.random.choice(..., p=all_probs, replace=False)`). It lowers the *plan*, i.e. makes a smaller fresh draw. I tested whether that cuts cycle 0 'in ConSam's own selection order' (real `ConsistencySampling.select` on the saved `b0_det_A` epoch-0 state, same numpy seed, `n` = 42,289 vs 37,289; `tools/partner_d2/c5fix_prefix_test.py`):\n")
w(md(["numpy seed", "pairs produced, full draw", "pairs produced, n − 5,000", "smaller draw is a prefix of the full draw", "overlap of the smaller draw with the full draw's first 37,282"], [[s, v["produced_full"], v["produced_cut"], v["cut_is_prefix_of_full"], f"{v['overlap_cut_vs_full_minus_last5000']} of {v['produced_cut']} ({100 * v['overlap_cut_vs_full_minus_last5000'] / v['produced_cut']:.1f}%)"] for s, v in pre.items()]))
w("The count comes out right (37,282) but the pairs are a different sample, not ConSam's own order. So the C5fix mechanism does **not** satisfy the stated condition and I used the fallback: run ConSam's cycle 0 exactly as C0 does (same RNG consumption), then drop the **last 5,000 pairs it produced, in its production order** (`cut_last`; 1,515 of them were must-link, 3,485 cannot-link in the gate run). The dropped pairs are removed from the selected set too, so ConSam may pick them later. M_orc's cycle 0 is thus a strict subset of C0's cycle 0.\n")
w("## Gate 1: flag-off identity (C0 s0 command, new code, through the epoch-10 cycle)\n")
w(f"Command = the P2b / C0 s0 command (`-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs -j 6 --deterministic --train-seed 0 --fast-rerank`) plus `--exit-after-epoch 10`, GPU 0, vs the archived `C0_consam_det/logs/resume_epoch10.pth` (`tools/partner_d2/gate1_compare.py`).\n")
rows = [[k, g1[k]["n"][0], g1[k]["n"][1], g1[k]["identical_list"], g1[k]["sha"][0][:16]] for k in ("ml_pairs", "cl_pairs", "sampler_ml", "sampler_cl")]
w(md(["list", "n (new)", "n (C0 s0)", "identical element for element, same order", "`_pairs_sha` (first 16)"], rows))
rows = [[g, v["tensors"], v["max_abs_diff"], v["not_bit_equal"]] for g, v in g1["model_groups"].items()]
w(md(["model tensor group", "tensors", "max abs diff", "tensors not bit-equal"], rows))
w(f"Memory bank features bit-equal: {g1['memory_features']['bit_equal']}, labels: {g1['memory_labels']['bit_equal']}; optimizer {g1['optimizer_equal']}, LR scheduler {g1['lr_scheduler_equal']}, torch / CUDA / numpy / python RNG states {g1['rng_torch_equal']} / {g1['rng_cuda_equal']} / {g1['rng_numpy_equal']} / {g1['rng_python_equal']}. **Verdict: PASS** (all {sum(v['tensors'] for v in g1['model_groups'].values())} model tensors bit-equal, max abs diff {g1['model_max_abs_diff']}).\n")
w("## Gate 2: flag-on, seed 0, through the epoch-10 cycle (cycle 1)\n")
w("Same command with `--merge-queries oracle20 --merge-q-per-cycle 1250 --merge-cycles 1,2,3,4 --consam-cycle0-cut 5000 --human-pair-cap 67358 --exit-after-epoch 10 --save-state ...`, GPU 3. (An epoch-0-only smoke test of the same flags with `--merge-cycles 0`, GPU 1, was run first to exercise the code path: cut 5,000, merge step 4.3 s, 1,250 questions; I stopped it after the merge step.)\n")
rec = g2["records"]; cut = g2["cut"][0]; cap = g2["cap"]
w(md(["item", "value"], [
    ["ConSam cycle-0 pairs after the cut (must be 42,282 − 5,000 = 37,282)", f"**{rec[0]['consumed_total']}** (ML {rec[0]['ml_total']} / CL {rec[0]['cl_total']}); cut: {cut['cut_ml']} ML + {cut['cut_cl']} CL; `shortfall` 7 as in C0"],
    ["ConSam cycle 1 (epoch 10) pairs", f"{rec[1]['consumed_this_cycle']} (C0 s0: 10,721); cumulative before the merge step {rec[1]['consumed_total']}"],
    ["merge questions asked at cycle 1", f"**{ml_new['asked']}**, all from the identity-sharing candidates ({ml_new['asked_from_sharing_candidates']}); candidates {ml_new['candidate_pairs']} of which sharing a GT identity {ml_new['candidate_pairs_sharing_identity']}; free merges 0; skipped as implied-different {ml_new['skipped_implied_different']}"],
    ["same / different", f"**{ml_new['same']} / {ml_new['different']}** ({100 * ml_new['different'] / ml_new['asked']:.1f}% wasted)"],
    ["units before / after the merge step", f"{ml_new['units_before']} → {ml_new['units_after']} ({ml_new['units_before'] - ml_new['units_after']} fewer for {ml_new['same']} 'same' answers; re-splitting by the CL repair, below)"],
    ["cumulative after the merge step", f"ML {rec[2]['ml_total']}, CL {rec[2]['cl_total']}, `consumed_total` **{rec[2]['consumed_total']}** = {rec[1]['consumed_total']} + {ml_new['asked']}; ML sha `{rec[2]['ml_sha256'][:16]}`, CL sha `{rec[2]['cl_sha256'][:16]}` (in the `[record]` line, `stage: after_merge`)"],
    ["pair cap at cycle 1", f"cap 67,358 − consumed {cap[1]['consumed']} − reserved merge questions {cap[1]['reserved_merge_questions']} = ConSam budget {cap[1]['allowed']}; ConSam produced only {rec[1]['consumed_this_cycle']} (its pool is smaller than the budget), so **the cap did not remove a single pair**. The log field `cap_binds: true` only says the budget was lowered below ConSam's 42,289; it does not mean pairs were cut (misleading name, left as is)"],
    ["merge step wall-clock", f"{ml_new['merge_step_seconds']} s (candidates, query loop, extra `constrained_clustering`)"],
]))
w("Per-dataset breakdown of the 1,250 merge questions (cycle 1):\n")
rows = [[k + (" (turtle)" if "Turtle" in k else ""), v["same"], v["different"], v["same"] + v["different"], f"{100 * (v['same'] + v['different']) / ml_new['asked']:.1f}%"] for k, v in ml_new["by_dataset"].items()]
w(md(["dataset", "same", "different", "questions", "share"], rows))
v = g2["validity"]
w("**Validity of the merge questions** (recomputed from the run's `resume_epoch10.pth`: the last 1,119 ML and 131 CL entries are the merge answers; `gate2_check.py`):\n")
w(md(["check", "count (of 1,250)"], [["self-pair (a = b)", v["self_pair"]], ["**cross-dataset (endpoints in different datasets)**", f"**{v['cross_dataset']}**"], ["answer already implied 'same' by the earlier ML/CL", v["implied_same"]], ["answer already implied 'different'", v["implied_different"]], ["pair already asked", v["already_asked"]], ["duplicate among the merge questions", v["duplicates_among_merge_questions"]], ["oracle answer equals GT", v["answer_matches_GT"]]]))
w("**The one failure.** Image 6651 (CatIndividualImages) was the medoid of a 6-image unit made of 4 DogFaceNet and 2 Cat images; the unit's majority dataset is Dog, so it was paired with a Dog unit, and the pair of medoids crossed datasets (answer 'different'). 19 of the 5,405 units at that state mix datasets. Cause: the medoid was the member closest to the centroid among *all* images. **Fix** (`594d2bc`, `unit_geometry`): the medoid is chosen among the images of the unit's majority dataset, so a question about two same-dataset units is always within one dataset. Verification: on the run's exact pre-merge labels every one of the 5,405 medoids is now in its unit's majority dataset (property holds for any features; image 6651's unit now has a Dog medoid), and an offline replay of the epoch-10 step gives 0 cross-dataset questions. **Not verified:** a real training run with the fix. The exact bank the run had at the merge step was not saved, so the replay (features = the epoch-10 bank after training) re-asks only " + f"{rep1['overlap_with_logged_questions']} of the 1,250 logged questions and cannot reproduce the original violation (the old code also gives 0 cross-dataset in the replay); it checks the invariant, not the original case.\n")
w("**Merged unit sizes: does the D1.1 behaviour show up?** From the two NP3 calls of epoch 10 saved by `--save-state` (identical inputs: " + str(g2["np3_inputs_identical"]) + f"). All {g2['same_answers_between_different_before_units']} 'same' answers between two different units end with both endpoints in one unit (the ML constraint is always honoured); the merge is *whole* (every image of both units in one unit afterwards) for {g2['same_answers_with_whole_merge_all_images_of_both_units_in_one_unit']} of them:\n")
w(md(["kind of 'same' answer", "answers", "whole merge", "share"], [[k, d["answers"], d["whole_merge"], f"{100 * d['whole_merge'] / d['answers']:.0f}%"] for k, d in g2["same_answers_whole_merge_by_kind"].items()]))
w(f"The remainder are merges that the cannot-link repair re-split (the merged cluster contained a CL pair, so it was split along its ML components; {g2['before_units_split_across_after_units']} of the {g2['units_before']} before-units ended up spread over more than one after-unit). Examples of merged sizes (parts → result): " + "; ".join(f"{'+'.join(map(str, e['parts']))}→{e['after']}" for e in g2["examples_merged"][:8]) + f". {g2['after_units_formed_from_ge2_before_units']} after-units were formed from two or more before-units. So D1.1's whole-cluster merge holds when no CL pair sits inside the merged cluster (all singleton–singleton merges, 79% of cluster–singleton, 46% of cluster–cluster) and is partly undone otherwise; D1.1 had no CL constraints.\n")
w("**Gate 2 verdict:** every numeric requirement met (cycle-0 count 37,282; questions asked 1,250; split, per-dataset counts, units before/after, merge behaviour reported; no self-pair, none implied, none repeated) **except 1 of 1,250 questions cross-dataset**, fixed afterwards and verified offline only.\n")
w("## Gate 3: offline consistency with D1.6 (seed 0, D1 epoch-50 state)\n")
w("The same `ask` routine applied to the D1 seed-0 state (`P_s0.npy`, fresh epoch-50 features, epoch-40 constraints), next to D1.6's ORACLE simulator on that state (`sim_d1.simulate`, budgets 1,250 / 2,500 / 5,000; `gate3_offline.py`). 'Replay of D1' = `ask(..., cand_units = fragment units)`, i.e. D1's candidate rule; 'as implemented' = every unit generates its 20-nearest candidates (the D2.1 design). Recovered = merges recovered pooled over all 13 datasets (1,840 needed); wasted = 'different' answers.\n")
rows = []
for r in g3["rows"]:
    rows.append([r["Q"], f"{r['sim_recovered']} / {r['sim_wasted']}", f"{r['replay_recovered']} / {r['replay_wasted']}", f"{r['run_recovered']} / {r['run_wasted']}", f"{r['run_recovered'] - r['sim_recovered']:+d} / {r['run_wasted'] - r['sim_wasted']:+d}"])
w(md(["Q", "D1.6 ORACLE simulator (recovered / wasted)", "replay of D1's candidate rule", "as implemented (all-unit candidates)", "as implemented − D1.6"], rows))
w(f"- D1.6's stored ORACLE row for s0 at 5,000: {g3['d16_stored_oracle_s0_5000']['recovered_all']} / {g3['d16_stored_oracle_s0_5000']['needed_all']} recovered, {g3['d16_stored_oracle_s0_5000']['wasted']} wasted: the simulator column reproduces it exactly; the replay of D1's rule reproduces the simulator **exactly at all three budgets**; the 1,250 answers are the first 1,250 of the 5,000 (prefix property: {g3['prefix_1250_of_5000']}).")
w(f"- The as-implemented rule differs by −8 / +15 / +15 recovered merges (0.4-0.8% of the 1,840) and by ≤ 15 wasted answers. Cause, measured: the all-unit rule has {g3['rows'][0]['run_candidates']:,} candidate pairs, {g3['rows'][0]['run_sharing_candidates']} sharing an identity, against {g3['rows'][0]['d1_candidates']:,} / {g3['rows'][0]['d1_sharing_candidates']} for D1 (D1 let only the fragment units generate candidate lists, and keyed the list by the identity's dataset rather than the unit's majority dataset: 35 of the 1,687 generating units differ), so a few more sharing pairs enter the first block and change the centroid order inside it. Memory bank vs fresh features is not involved here (both use the same features). The medoid fix changed nothing on this state (identical rows before and after: `gate3_offline_before_medoid_fix.json`).")
w("**Gate 3 verdict: PASS** (exact on D1's rule; ≤ 0.8% of needed merges and ≤ 15 wasted answers apart under the as-implemented rule, cause identified).\n")
w("## Cost table for the launch (no runs)\n")
w(f"Measured in gate 2 (seed 0, GPU 3, a shared node: every GPU carries other tenants; load average 85-96 on 224 cores when this report was written, ~125 during D1): plain epoch (rerank + DBSCAN + 400 iterations, epochs 2-9) **{plain:.2f} min**; start-up to the epoch-0 constraints {startup:.1f} min; evaluation after epochs 9, 19, ... {ev:.1f} min each; an AL epoch's select at epoch 10 {sel10:.1f} min; **merge step {ml_new['merge_step_seconds']} s per cycle** (included in the select figure); final best-model test evaluation assumed {final_eval_min:.0f} min (H0 measured 4.4 min unloaded; not measured here).\n")
w(md(["item", "per seed", "4 seeds"], [
    ["start-up", f"{startup / 60:.2f} h", f"{4 * startup / 60:.1f} h"], ["50 plain epochs", f"{50 * plain / 60:.2f} h", f"{4 * 50 * plain / 60:.1f} h"],
    ["4 AL selects (epochs 10-40, merge included)", f"{4 * sel10 / 60:.2f} h", f"{16 * sel10 / 60:.1f} h"], ["5 evaluations", f"{5 * ev / 60:.2f} h", f"{20 * ev / 60:.1f} h"],
    ["final test evaluation", f"{final_eval_min / 60:.2f} h", f"{4 * final_eval_min / 60:.1f} h"], ["**total**", f"**{per_seed_h:.1f} h**", f"**{4 * per_seed_h:.1f} GPU-h**"]]))
w(f"Projection **{4 * per_seed_h:.1f} GPU-h ≤ 70** at this load (margin {70 - 4 * per_seed_h:.1f} GPU-h, i.e. 3-4%; the C0 seeds 1-3 took 15.5-16.1 h each under the earlier load, so the margin is thin and moves with the node's load; an unloaded node would be ~35 GPU-h by the P2b timing). The extra time of the merge arm itself is ~20 s per run.\n")
gst = sh("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits").splitlines()
bus = {l.split(",")[1].strip(): l.split(",")[0].strip() for l in sh("nvidia-smi --query-gpu=index,gpu_bus_id --format=csv,noheader").splitlines()}
beca = set()
for l in sh("nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader").splitlines():
    b, pid = [x.strip() for x in l.split(",")]
    try:
        if "beca-al" in os.readlink(f"/proc/{pid}/cwd"): beca.add(bus.get(b))
    except OSError: pass
live = sh("BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks python3 scripts/gpu_locks.py busy").split()
rows = []; ok = 0
for l in gst:
    i, fr = [x.strip() for x in l.split(",")]; passes = int(fr) >= 16384 and i not in beca and i not in live; ok += passes
    rows.append([i, f"{int(fr) / 1024:.1f}", "yes" if int(fr) >= 16384 else "no", "beca-al → excluded" if i in beca else "", "live slot" if i in live else "none", "**passes**" if passes else "no"])
w(f"GPU status at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} (snapshot): **{ok} card(s) pass** (≥ 16 GiB free, no live slot, no beca-al process).\n")
w(md(["GPU", "free GiB", "≥ 16 GiB", "note", "slot lock", "usable"], rows))
w("## Launch status\n")
w("**Not launched.** The launch conditions were (a) gates 1, 2, 3 all pass, (b) projected total ≤ 70 GPU-h, (c) ≥ 4 non-beca-al cards pass the gate. Status: (a) gate 2 had one failed validity check, fixed in code but not re-run → **not met**; (b) " + f"{4 * per_seed_h:.1f} GPU-h → met; (c) {ok} card(s) right now" + (" → met" if ok >= 4 else " → fewer than 4, the launcher would queue the rest behind the slot lock") + ". I stopped on (a) rather than start ~68 GPU-h on code that no real run has exercised.\n")
w("Everything for the launch is ready and committed:\n")
w("```\ncd /storage/dd25007/AAS-ideas\nsetsid nohup tools/partner_d2/launch_morc.sh > /bhallukah/dd25007/phaseD2/logs/launch_morc.log 2>&1 &\ntools/partner_d2/status.sh      # per seed: epoch, last AL cycle, consumed_total, GPU, alive\n```\n")
w("`launch_morc.sh` starts seeds 0-3 (`--train-seed s`, `--human-pair-cap` 67358 / 68413 / 66129 / 67358 = the C0 totals of Phase A A4c) through `scripts/run_resumable.sh` (detached, resumable at epochs 10/20/30/40, slot-locked) into `/bhallukah/dd25007/phaseD2/runs/M_orc/s{0..3}/`, picking for each seed a card that passes the gate (never one with a beca-al process, never one with a live slot) and waiting 5 min between retries if none does. `tools/partner_d2/evaluate.py` (written, not run on real runs; its `--selftest` only checks the code path with C0 as both arms) applies the decision rule below to the finished runs. Expected finish if launched now: ~17 h per seed under the present load, i.e. about 17-20 h after the last seed starts.\n")
w("Options: **(1)** say go and I launch now (fix verified offline); **(2)** re-gate first: the same gate-2 command with the fixed code costs ~3.8 GPU-h and would put this phase at ~12 GPU-h, above the 10 you approved.\n")
w("## Pre-registered decision rule for the later 4-seed launch (verbatim)\n")
w("""Compare M_orc (seeds 0–3) with C0 (seeds 0–3, existing runs), macro mAP over the 13 datasets:
- **BOUND PASSES** if mean(M_orc) − mean(C0) ≥ +1.0 pp **and** the exact two-sided permutation p < 0.05 (70 splits, 4 + 4) **and** every M_orc seed's total pairs ≤ its C0 seed's total.
- **DIRECTION CLOSED** if mean(M_orc) − mean(C0) < +0.5 pp.
- **Otherwise inconclusive**: report and decide; no extra seeds without a new rule.
- Also report micro mAP, per-dataset mAP (mean ± sd), and the per-dataset share of merge questions and of "same" answers. Turtles must be reported individually.
""")
w("## Not measured, and why\n")
w("""- **The fixed code in a real run.** Gate 2 ran before the medoid fix; the fix is verified by an invariant check on the run's exact labels and an offline replay, not by a training run (re-gate ≈ 3.8 GPU-h, above the approved cap).
- **The exact bank at the merge step.** The memory bank at the start of epoch 10 was not saved (`resume_epoch10.pth` holds the bank after epoch 10's training), so the replay is approximate and cannot reproduce the logged questions one for one.
- **Cycles 2-4 of the merge arm and the cap in anger.** Only cycle 1 was run. The hard pair cap did not bind at cycle 1 (ConSam produced 9,880 against a budget of 25,076); whether it binds at cycle 4 (C0 s0 spends only 2,439 pairs there) is unknown until the runs; if it binds, ConSam's draw at that cycle is simply smaller (`limit_budget`), and `[human-pair-cap]` lines record it.
- **M_orc's mAP.** No claim about accuracy is made; gate 2 stops at epoch 10, whose evaluation (epoch 9, 47.4% macro on seed 0 in this run) is not comparable to anything reported here.
- **Final-test evaluation time** (8 min assumed) and the node's load during the launch: the 4-seed projection moves with both.
- **Whether `shortfall` should be read as a cap effect.** In the gate-2 log `shortfall` at cycle 1 (15,196) is the unused part of the budget (pool smaller than the budget), as in C0, not a cap effect.
- **No p-values or effect sizes** are given for gates; they are checks, not tests.
""")
open(f"{REPO}/reports/phaseD2_1_gate.md", "w").write("\n".join(out)); print("written", sum(len(x) for x in out))
