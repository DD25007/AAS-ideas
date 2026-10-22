"""D2.1 gate 2 checks on the M_orc seed-0 run stopped after epoch 10: counts from the log, validity of the merge questions (within-dataset, no self-pair, not implied by
the earlier ML/CL, no duplicates), merged unit sizes (does the D1.1 whole-cluster merge show up).  usage: gate2_check.py <run_dir> <state_dir>"""
import sys, re, json, glob, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas")
import numpy as np, torch
run, state = sys.argv[1], sys.argv[2]
log = open(sorted(glob.glob(f"{run}/attempt_*.log"))[-1], errors="replace").read()
def lines(tag): return [json.loads(l.split(tag, 1)[1]) for l in log.splitlines() if tag in l]
out = {"cut": lines("[consam-cycle0-cut] "), "cap": lines("[human-pair-cap] "), "merge": lines("[merge-queries] ")}
recs = [r for r in lines("[record] ")]
out["records"] = [{k: r.get(k) for k in ("epoch", "cycle", "stage", "ml_total", "cl_total", "consumed_total", "consumed_this_cycle", "shortfall", "ml_sha256", "cl_sha256")} for r in recs]
# ---- validity of the epoch-10 merge questions
st = torch.load(f"{run}/logs/resume_epoch10.pth", map_location="cpu", weights_only=False)
ml = [tuple(map(int, p)) for p in st["ml_pairs"]]; cl = [tuple(map(int, p)) for p in st["cl_pairs"]]
m = out["merge"][-1]; ns, nd = m["same"], m["different"]
ans = [(a, b, True) for a, b in ml[len(ml) - ns:]] + [(a, b, False) for a, b in cl[len(cl) - nd:]]
pre_ml, pre_cl = ml[:len(ml) - ns], cl[:len(cl) - nd]
pool = np.load("/storage/dd25007/AAS-ideas/tools/fragment_sim/data/pool.npz"); dset, pid = pool["dset"], pool["pid"]
p = np.arange(len(dset))
def find(x):
    while p[x] != x: p[x] = p[p[x]]; x = p[x]
    return x
for a, b in pre_ml:
    if a != b:
        ra, rb = find(a), find(b)
        if ra != rb: p[rb] = ra
blocks = set()
for a, b in pre_cl:
    ra, rb = find(a), find(b)
    if ra != rb: blocks.add((min(ra, rb), max(ra, rb)))
prior = {frozenset(x) for x in pre_ml + pre_cl}
chk = collections.Counter()
for a, b, same in ans:
    chk["total"] += 1
    chk["self_pair"] += int(a == b); chk["cross_dataset"] += int(dset[a] != dset[b])
    ra, rb = find(a), find(b)
    chk["implied_same"] += int(ra == rb); chk["implied_different"] += int((min(ra, rb), max(ra, rb)) in blocks)
    chk["already_asked"] += int(frozenset((a, b)) in prior)
    chk["answer_matches_GT"] += int((pid[a] == pid[b]) == same)
chk["duplicates_among_merge_questions"] = len(ans) - len({frozenset((a, b)) for a, b, _ in ans})
out["validity"] = dict(chk); out["tail_lengths"] = {"same": ns, "different": nd, "ml_total": len(ml), "cl_total": len(cl)}
# ---- merged unit sizes from the two NP3 calls of epoch 10
files = sorted(glob.glob(f"{state}/cc_call*_epoch10.npz"))
calls = [(f, np.load(f)) for f in files]
np3 = [c for f, c in calls[-2:]]
lin0, lout0, lin1, lout1 = np3[0]["labels_in"], np3[0]["labels_out"], np3[1]["labels_in"], np3[1]["labels_out"]
out["np3_inputs_identical"] = bool(np.array_equal(lin0, lin1)); out["np3_files"] = [f.split("/")[-1] for f, _ in calls[-2:]]
sz0 = np.bincount(np.unique(lout0, return_inverse=True)[1])
u0 = np.unique(lout0, return_inverse=True)[1]; u1 = np.unique(lout1, return_inverse=True)[1]
out["units_before"], out["units_after"] = int(u0.max() + 1), int(u1.max() + 1)
# after-units made of >= 2 before-units
key = np.unique(u1.astype(np.int64) * (u0.max() + 1) + u0)
after_of, before_of = key // (u0.max() + 1), key % (u0.max() + 1)
parts = collections.defaultdict(list)
for a, b in zip(after_of.tolist(), before_of.tolist()): parts[a].append(b)
merged = {a: bs for a, bs in parts.items() if len(bs) >= 2}
sizes_before = np.bincount(u0); sizes_after = np.bincount(u1)
out["after_units_formed_from_ge2_before_units"] = len(merged)
out["examples_merged"] = [{"parts": [int(sizes_before[b]) for b in bs], "after": int(sizes_after[a])} for a, bs in list(merged.items())[:12]]
out["merged_after_unit_size_eq_sum_of_parts"] = all(int(sizes_after[a]) == int(sum(sizes_before[b] for b in bs)) for a, bs in merged.items())
# before-units whose images are split over >= 2 after-units (CL repair re-split)
split = sum(1 for b in range(u0.max() + 1) if len(np.unique(u1[u0 == b])) > 1)
out["before_units_split_across_after_units"] = int(split)
out["images_relabelled"] = int((lout0 != lout1).sum())
sing_before, sing_after = int((sizes_before == 1).sum()), int((sizes_after == 1).sum()); out["singletons_before_after"] = [sing_before, sing_after]
json.dump(out, open("/bhallukah/dd25007/phaseD2/out/gate2_check.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str)[:6000])

# ---- per 'same' answer: do both endpoints end in one unit, and is the merge whole (every image of both before-units in that one unit)?
whole = both = 0; sz_rows = []
for a, b, same in ans:
    if not same: continue
    ua, ub = u0[a], u0[b]
    if ua == ub:
        out.setdefault("same_answers_already_same_unit", 0); out["same_answers_already_same_unit"] += 1; continue
    ends_together = u1[a] == u1[b]; both += int(ends_together)
    img = np.where((u0 == ua) | (u0 == ub))[0]
    w = len(set(u1[img].tolist())) == 1; whole += int(w)
    sz_rows.append((int(sizes_before[ua]), int(sizes_before[ub]), int(ends_together), int(w)))
n_same_cross = sum(1 for a, b, s in ans if s and u0[a] != u0[b])
out["same_answers_between_different_before_units"] = n_same_cross
out["same_answers_whose_endpoints_end_in_one_unit"] = both
out["same_answers_with_whole_merge_all_images_of_both_units_in_one_unit"] = whole
kinds = {"cluster-cluster": lambda r: r[0] > 1 and r[1] > 1, "cluster-singleton": lambda r: (r[0] > 1) != (r[1] > 1), "singleton-singleton": lambda r: r[0] == 1 and r[1] == 1}
out["same_answers_whole_merge_by_kind"] = {k: {"answers": sum(1 for r in sz_rows if f(r)), "whole_merge": sum(r[3] for r in sz_rows if f(r))} for k, f in kinds.items()}
json.dump(out, open("/bhallukah/dd25007/phaseD2/out/gate2_check.json", "w"), indent=1, default=str)
print({k: out[k] for k in out if k.startswith("same_answers")})
