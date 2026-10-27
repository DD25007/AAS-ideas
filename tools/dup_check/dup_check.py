"""Byte-identical image files in the 13-dataset combined subset (split-seed 0): per-dataset groups, multi-identity groups, cross-split groups; and C0 seed 0's final ML/CL pairs
(resume_epoch40.pth) that touch such files.  CPU, read-only.  Inputs from /bhallukah/dd25007/dupcheck/ (splits.json = dataset.train/gallery/query as train_al.get_data builds them,
sha256.json = sha256 of every file).  Output: $OUT/dup_check.json (+ prints the markdown tables used in reports/dup_check.md)."""
import json, collections, sys, torch, numpy as np
OUT = "/bhallukah/dd25007/dupcheck"
S = json.load(open(f"{OUT}/splits.json")); H = json.load(open(f"{OUT}/sha256.json"))
RES = "/bhallukah/dd25007/archive/idea-1/runs/C0_consam_det/logs/resume_epoch40.pth"
dsof = lambda p: p.split("/images/")[1].split("/")[0]
SPL = {"pool": "train", "gallery": "gallery", "query": "query"}
# one record per (split, file): path, identity
rec = [(sp, p, pid) for sp, k in SPL.items() for p, pid in S[k]]
paths_in = collections.defaultdict(set)
for sp, p, pid in rec: paths_in[p].add(sp)
same_path_cross = {p: sorted(v) for p, v in paths_in.items() if len(v) > 1}
groups = collections.defaultdict(list)       # sha -> [(split, path, identity)]
for sp, p, pid in rec: groups[H[p]].append((sp, p, pid))
DS = sorted({dsof(p) for _, p, _ in rec})
cnt = {d: collections.Counter() for d in DS + ["ALL"]}
ex = []
gmeta = {}
for sh, g in groups.items():
    ds = {dsof(p) for _, p, _ in g}; ids = {pid for _, _, pid in g}; sps = {sp for sp, _, _ in g}
    d0 = sorted(ds)[0]; gmeta[sh] = dict(n=len(g), n_ids=len(ids), splits=sorted(sps), datasets=sorted(ds))
    for d in {d0, "ALL"}:
        c = cnt[d]; c["groups_total"] += 1
        if len(g) < 2: continue
        c["groups"] += 1; c["files_in_groups"] += len(g); c["max_group"] = max(c["max_group"], len(g))
        if len(ids) > 1: c["multi_id"] += 1; c["multi_id_files"] += len(g)
        if len(ds) > 1: c["multi_dataset"] += 1
        if len(sps) == 1: c["within_one_split_only"] += 1
        if {"pool", "gallery"} <= sps: c["pool-gallery"] += 1
        if {"pool", "query"} <= sps: c["pool-query"] += 1
        if {"gallery", "query"} <= sps: c["gallery-query"] += 1
        if len(sps) == 3: c["all_three"] += 1
        if len(sps) > 1 and len(ids) > 1: c["cross_split_and_multi_id"] += 1
        if len(sps) > 1 and len(ids) == 1: c["cross_split_same_id"] += 1
        if len(g) > 1 and len({p for _, p, _ in g}) == 1: c["same_path_repeated"] += 1
    if len(g) >= 2 and len(ids) > 1: ex.append((len(g), sh, g))
for sp, p, pid in rec:
    for d in (dsof(p), "ALL"): cnt[d]["files_" + sp] += 1
ex.sort(key=lambda x: (-x[0], x[1]))
# ---------------------------------------------------------------- C0 seed 0 pairs
R = torch.load(RES, map_location="cpu", weights_only=False); ml, cl = R["ml_pairs"], R["cl_pairs"]
tr = sorted(S["train"]); pool_paths = [p for p, _ in tr]; pool_id = [pid for _, pid in tr]; pool_ds = [dsof(p) for p in pool_paths]
pool_sha = [H[p] for p in pool_paths]
gsz = {sh: len(g) for sh, g in groups.items()}
dup = np.array([gsz[s] >= 2 for s in pool_sha]); mid = np.array([gmeta[s]["n_ids"] > 1 and gsz[s] >= 2 for s in pool_sha])
xs = np.array([gsz[s] >= 2 and len(gmeta[s]["splits"]) > 1 for s in pool_sha])           # group has files in more than one split
other_pool = np.array([sum(1 for sp, _, _ in groups[s] if sp == "pool") >= 2 for s in pool_sha])       # another pool file in the group
pc = {k: collections.Counter() for k in DS + ["ALL"]}
def tally(name, pairs):
    for a, b in pairs:
        for d in {pool_ds[a], "ALL"}:
            c = pc[d]; c[name + "_n"] += 1
            if a == b: c[name + "_self"] += 1
            if dup[a] or dup[b]: c[name + "_touch_dup"] += 1
            if (dup[a] or dup[b]) and a != b: c[name + "_touch_dup_nonself"] += 1
            if mid[a] or mid[b]: c[name + "_touch_multiid_group"] += 1
            if xs[a] or xs[b]: c[name + "_touch_crosssplit_group"] += 1
            if a != b and pool_sha[a] == pool_sha[b]:
                c[name + "_same_hash_pair"] += 1
                c[name + ("_same_hash_gt_same" if pool_id[a] == pool_id[b] else "_same_hash_gt_diff")] += 1
            if a != b and pool_ds[a] != pool_ds[b]: c[name + "_cross_dataset"] += 1
tally("ML", ml); tally("CL", cl)
res = dict(files={k: len(S[v]) for k, v in SPL.items()}, unique_paths=len(paths_in), unique_hashes=len(groups), same_path_in_two_splits=len(same_path_cross),
           per_dataset={d: dict(cnt[d]) for d in DS + ["ALL"]}, pairs={d: dict(pc[d]) for d in DS + ["ALL"]},
           pool_files_in_dup_groups=int(dup.sum()), pool_files_in_multiid_groups=int(mid.sum()), pool_files_in_crosssplit_groups=int(xs.sum()),
           examples=[dict(n=n, sha=sh[:16], files=[(sp, p.split("/images/")[1], pid) for sp, p, pid in g][:6]) for n, sh, g in ex[:12]],
           n_ml=len(ml), n_cl=len(cl), resume_epoch=int(R["epoch"]))
json.dump(res, open(f"{OUT}/dup_check.json", "w"), indent=1, default=str)
print(json.dumps({k: res[k] for k in ("files", "unique_paths", "unique_hashes", "same_path_in_two_splits", "pool_files_in_dup_groups", "pool_files_in_multiid_groups", "pool_files_in_crosssplit_groups", "n_ml", "n_cl")}))
print(json.dumps(res["per_dataset"]["ALL"])); print(json.dumps(res["pairs"]["ALL"]))
