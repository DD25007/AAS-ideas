"""tables for reports/nometa_check.md from /bhallukah/dd25007/nometa/state_*.json, plus the cross-dataset / cross-species pairs of C0 seed 0's final ML/CL lists"""
import sys, json
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import numpy as np, torch
import e2lib as L
O = "/bhallukah/dd25007/nometa"; SEEDS = range(4); EPS = (20, 30, 40)
S = {(s, ep): json.load(open(f"{O}/state_s{s}_ep{ep}.json")) for s in SEEDS for ep in EPS}
ms = lambda x: f"{np.mean(x):.1f} ± {np.std(x, ddof=1):.1f}"
A = ["FUSE_U", "FUSE_U-NOMETA", "FUSE_U-NOMETA-RH"]
print("### per seed-cycle (merges recovered / questions answered 'same' of 1,250 / cross-dataset questions / cross-species questions)")
print("| seed | cycle | needed merges | FUSE_U | FUSE_U-NOMETA | NOMETA − FUSE_U (recovered) | NOMETA-RH (sensitivity) | NOMETA candidate pairs (cross-dataset / cross-species) | FUSE_U candidate pairs |\n|---|---|---|---|---|---|---|---|---|")
for (s, ep), d in S.items():
    a = d["arms"]; f = lambda n: f'{a[n]["recovered"]} / {a[n]["same"]} / {a[n]["cross_dataset"]} / {a[n]["cross_species"]}'
    print(f'| {s} | {ep // 10} | {sum(d["needed_pre"].values())} | {f("FUSE_U")} | {f("FUSE_U-NOMETA")} | {a["FUSE_U-NOMETA"]["recovered"] - a["FUSE_U"]["recovered"]:+d} | {f("FUSE_U-NOMETA-RH")} | {a["FUSE_U-NOMETA"]["candidate_pairs"]} ({a["FUSE_U-NOMETA"]["candidate_pairs_cross_dataset"]} / {a["FUSE_U-NOMETA"]["candidate_pairs_cross_species"]}) | {a["FUSE_U"]["candidate_pairs"]} |')
print("\n### mean ± sd over the 12 seed-cycles (ddof = 1)")
print("| arm | merges recovered | 'same' share % | cross-dataset questions | cross-species questions | total cross-dataset / cross-species (12 states) |\n|---|---|---|---|---|---|")
for n in A:
    rec = [S[k]["arms"][n]["recovered"] for k in S]; sh = [100 * S[k]["arms"][n]["same"] / S[k]["arms"][n]["n"] for k in S]; cd = [S[k]["arms"][n]["cross_dataset"] for k in S]; cs = [S[k]["arms"][n]["cross_species"] for k in S]
    print(f"| {n} | {ms(rec)} | {ms(sh)} | {ms(cd)} | {ms(cs)} | {sum(cd)} / {sum(cs)} |")
print("\n### paired difference NOMETA − FUSE_U over the 12 seed-cycles (and NOMETA-RH − FUSE_U)")
print("| quantity | NOMETA − FUSE_U | NOMETA-RH − FUSE_U |\n|---|---|---|")
for lab, key in (("merges recovered", "recovered"), ("'same' answers", "same")):
    r = []
    for n in A[1:]:
        d = [S[k]["arms"][n][key] - S[k]["arms"]["FUSE_U"][key] for k in S]; r.append(f"{ms(d)} (min {min(d):+d}, max {max(d):+d}, positive in {sum(x > 0 for x in d)} of 12)")
    print(f"| {lab} | {r[0]} | {r[1]} |")
sh = lambda n: [100 * S[k]["arms"][n]["same"] / S[k]["arms"][n]["n"] - 100 * S[k]["arms"]["FUSE_U"]["same"] / S[k]["arms"]["FUSE_U"]["n"] for k in S]
print(f"| 'same' share, pp | {ms(sh('FUSE_U-NOMETA'))} | {ms(sh('FUSE_U-NOMETA-RH'))} |")
print("\n### by cycle: mean over the 4 seeds of merges recovered")
print("| cycle | FUSE_U | NOMETA | NOMETA-RH |\n|---|---|---|---|")
for ep in EPS: print(f"| {ep // 10} | " + " | ".join(f'{np.mean([S[(s, ep)]["arms"][n]["recovered"] for s in SEEDS]):.1f}' for n in A) + " |")
print("\n### per seed, cycles 2–4 summed (merges recovered)")
print("| arm | s0 / s1 / s2 / s3 | mean |\n|---|---|---|")
for n in A:
    t = [sum(S[(s, ep)]["arms"][n]["recovered"] for ep in EPS) for s in SEEDS]; print(f"| {n} | {' / '.join(map(str, t))} | {np.mean(t):.1f} |")
print("\nFUSE_U re-run equals E3's saved FUSE_U (recovered and same) on:", sum(d["fuse_u_equals_e3_saved"] for d in S.values()), "of 12 states; stop reasons NOMETA:", sorted({d["arms"]["FUSE_U-NOMETA"]["stop"] for d in S.values()}))
# C0 seed 0 final lists
P = L.pool(); ds, sp, dset = P["ds"], P["species_img"], P["dset"]
st = torch.load("/bhallukah/dd25007/archive/idea-1/runs/C0_consam_det/logs/resume_epoch40.pth", map_location="cpu", weights_only=False)
print("\n### C0 seed 0, final ML/CL lists (resume_epoch40, 22,524 ML / 44,834 CL)")
print("| list | pairs | self-pairs (a, a) | cross-dataset | cross-species | cross-dataset, same species |\n|---|---|---|---|---|---|")
for nm, key in (("ML", "sampler_ml"), ("CL", "sampler_cl")):
    pr = np.array(st[key]); a, b = pr[:, 0], pr[:, 1]
    cdv, csv_ = ds[a] != ds[b], sp[a] != sp[b]
    print(f"| {nm} | {len(pr)} | {int((a == b).sum())} | {int(cdv.sum())} | {int(csv_.sum())} | {int((cdv & ~csv_).sum())} |")
pr = np.vstack([np.array(st["sampler_ml"]), np.array(st["sampler_cl"])]); a, b = pr[:, 0], pr[:, 1]
cdv, csv_ = ds[a] != ds[b], sp[a] != sp[b]
print(f"| ML + CL | {len(pr)} | {int((a == b).sum())} | {int(cdv.sum())} ({100 * cdv.mean():.2f}%) | {int(csv_.sum())} ({100 * csv_.mean():.2f}%) | {int((cdv & ~csv_).sum())} |")
print("logged [record] cross_dataset_pairs per cycle (epochs 0/10/20/30/40): 466 / 891 / 1274 / 1440 / 1582  (cumulative)")
