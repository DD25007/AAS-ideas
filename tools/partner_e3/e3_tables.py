"""E3 tables and the pre-registered adoption rule, applied mechanically (CPU).  usage: e3_tables.py -> stdout (markdown) + <E3>/out/e3_summary.json"""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e3")
import e3lib as E, e2lib as L
import numpy as np
P = L.pool(); ARMS = ["FUSE_U", "V1", "V2", "V3", "V4", "R_DINO", "B", "ORACLE"]; VARS = ["V1", "V2", "V3", "V4"]; SEEDS = range(4); EPS = (20, 30, 40)
S = {(s, ep): json.load(open(f"{E.E3}/out/state_s{s}_ep{ep}.json")) for s in SEEDS for ep in EPS}
ds2sp = {d: P["species_img"][np.where(P["dset"] == d)[0][0]] for d in P["ds_names"]}
ms = lambda x: f"{np.mean(x):.1f} ± {np.std(x, ddof=1):.1f}"
res = {}
print("## reproduction (FUSE_U of this test bed vs the logged M_FU questions of the cycle)")
print("| seed | cycle | positions equal (of 1,250) | first divergence | same unordered pairs (of 1,250) | answers equal where the pair is equal |\n|---|---|---|---|---|---|")
rep = []
for (s, ep), d in S.items():
    r = d["reproduction"]; rep.append(r); print(f"| {s} | {ep // 10} | {r['same_position']} | {r['first_divergence']} | {r['set_overlap']} | {r['answers_equal_where_positions_equal']} |")
print(f"totals: positions equal {sum(r['same_position'] for r in rep)} of {len(rep) * 1250}; pairs in common {sum(r['set_overlap'] for r in rep)} of {len(rep) * 1250}; min/median first divergence {min(r['first_divergence'] for r in rep if r['first_divergence'] is not None)} / {int(np.median([r['first_divergence'] for r in rep if r['first_divergence'] is not None]))}; states with no divergence: {sum(r['first_divergence'] is None for r in rep)}")
print("\n## per arm: merges recovered per seed-cycle, same share, cliffs (mean ± sd over the 12 seed-cycles)")
print("| arm | merges recovered | same share % | cliffs (total of 12 / mean) | recovered per seed, cycles 2–4 summed (s0 / s1 / s2 / s3) | mean of the per-seed sums |\n|---|---|---|---|---|---|")
tot = {}
for a in ARMS:
    rec = [S[k]["arms"][a]["recovered"] for k in S]; sh = [100 * S[k]["arms"][a]["same"] / S[k]["arms"][a]["n"] for k in S]; cl = [S[k]["arms"][a]["cliffs"] for k in S]
    tot[a] = [sum(S[(s, ep)]["arms"][a]["recovered"] for ep in EPS) for s in SEEDS]
    print(f"| {a} | {ms(rec)} | {ms(sh)} | {sum(cl)} / {np.mean(cl):.2f} | {' / '.join(map(str, tot[a]))} | {np.mean(tot[a]):.1f} |")
print("\nneeded merges at the cycle start (all species), per state:", {f"s{s} c{ep // 10}": S[(s, ep)]["needed_pre"] and sum(S[(s, ep)]["needed_pre"].values()) for (s, ep) in S})
print("\n## per species: questions / same-rate % / merges recovered, sum over cycles 2–4, mean over the 4 seeds")
spl = sorted(set(P["species_img"].tolist()))
def per(a, sp, key):
    return np.mean([sum(S[(s, ep)]["arms"][a]["per_species"][sp][key] for ep in EPS) for s in SEEDS])
for sp in ("sea star", "cat"):
    print(f"\n**{sp}**\n| arm | questions | same-rate % | merges recovered | needed at the three cycle starts (sum) |\n|---|---|---|---|---|")
    for a in ARMS:
        q, sm = per(a, sp, "questions"), per(a, sp, "same"); print(f"| {a} | {q:.0f} | {100 * sm / q if q else float('nan'):.0f} | {per(a, sp, 'recovered'):.1f} | {per(a, sp, 'needed_pre'):.0f} |")
print("\n**all species: merges recovered (sum over cycles 2–4, mean over 4 seeds) / questions**\n| species | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
for sp in spl: print(f"| {sp} | " + " | ".join(f"{per(a, sp, 'recovered'):.0f} / {per(a, sp, 'questions'):.0f}" for a in ARMS) + " |")
print("\n## share of the cycle's 1,250 questions per species vs M_DINO's logged share (mean over the 12 seed-cycles, %)")
md = collections.defaultdict(list)
for s in SEEDS:
    for r in L.records("M_DINO", s):
        mq = r.get("merge")
        if mq and "by_dataset" in mq and r["epoch"] in EPS:
            c = collections.Counter()
            for d, v in mq["by_dataset"].items(): c[ds2sp[d]] += v["same"] + v["different"]
            for sp in spl: md[sp].append(100 * c[sp] / mq["asked"])
print("| species | M_DINO (logged) | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS))
for sp in spl:
    row = [f"{np.mean(md[sp]):.1f}"]
    for a in ARMS: row.append(f"{np.mean([100 * S[k]['arms'][a]['per_species'][sp]['questions'] / S[k]['arms'][a]['n'] for k in S]):.1f}")
    print(f"| {sp} | " + " | ".join(row) + " |")
print("\n## decision table (pre-registered adoption rule)")
print("| variant | 1a. total recovered ≥ FUSE_U on every seed (per-seed sums) | 1b. mean ≥ 1.05 × FUSE_U | 2. SeaStar recovered ≥ 0.8 × R_DINO (variant / R_DINO) | 3. cliffs ≤ half of FUSE_U's (variant / FUSE_U) | earns the arm |\n|---|---|---|---|---|---|")
sea = lambda a: np.mean([sum(S[(s, ep)]["arms"][a]["per_species"]["sea star"]["recovered"] for ep in EPS) for s in SEEDS])
cl_tot = lambda a: sum(S[k]["arms"][a]["cliffs"] for k in S)
passing = []
for v in VARS:
    c1a = all(tot[v][i] >= tot["FUSE_U"][i] for i in range(4)); c1b = np.mean(tot[v]) >= 1.05 * np.mean(tot["FUSE_U"]); c2 = sea(v) >= 0.8 * sea("R_DINO"); c3 = cl_tot(v) <= 0.5 * cl_tot("FUSE_U")
    ok = c1a and c1b and c2 and c3; passing.append((v, ok, np.mean(tot[v])))
    print(f"| {v} | {c1a} ({' / '.join(map(str, tot[v]))} vs {' / '.join(map(str, tot['FUSE_U']))}) | {c1b} ({np.mean(tot[v]):.1f} vs {1.05 * np.mean(tot['FUSE_U']):.1f}) | {c2} ({sea(v):.1f} vs 0.8 × {sea('R_DINO'):.1f} = {0.8 * sea('R_DINO'):.1f}) | {c3} ({cl_tot(v)} vs {cl_tot('FUSE_U')}) | **{'YES' if ok else 'no'}** |")
win = [p for p in passing if p[1]]
print("\nVERDICT:", ("earns the end-to-end arm: " + max(win, key=lambda p: p[2])[0] + f" (passing: {[p[0] for p in win]})") if win else "no variant passes; M_FU stays the method")
print("\n## equivalence and permuted-GT checks (seed 0)")
for ep in EPS:
    d = S[(0, ep)]; print(f"cycle {ep // 10}: equivalence with infra.merge_fuse.ask_fuse {d['equivalence_with_infra']}; permuted (2 permutations, teacher forcing) identical: " + ", ".join(f"{k} {all(x['identical'] for x in v)}" for k, v in d["permuted"].items()))
print("\n## per state recovered / cliffs")
print("| seed | cycle | needed | " + " | ".join(ARMS) + " |\n|---|---|---|" + "---|" * len(ARMS))
for (s, ep), d in S.items(): print(f"| {s} | {ep // 10} | {sum(d['needed_pre'].values())} | " + " | ".join(f"{d['arms'][a]['recovered']} / {d['arms'][a]['cliffs']}" for a in ARMS) + " |")
json.dump(dict(tot={a: tot[a] for a in ARMS}, sea={a: sea(a) for a in ARMS}, cliffs={a: cl_tot(a) for a in ARMS}, passing=[(p[0], bool(p[1]), float(p[2])) for p in passing]), open(f"{E.E3}/out/e3_summary.json", "w"), indent=1)
