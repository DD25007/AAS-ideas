"""Phase W Part 2: aggregate the per-merge records of the 12 K-R states and apply the pre-registered rule (reports/phaseW_prereg.md section 4):
CANDIDATE-LIMITED for turtles iff, pooled over the four turtle datasets and the 12 states, >= 30% of the needed merges lie outside the candidate union (bank-20 u DINOv2-20).
usage: part2_aggregate.py -> /bhallukah/dd25007/phaseW/part2/part2_result.json (+ part2_tables.md)"""
import json, glob, collections
import numpy as np
PD = "/bhallukah/dd25007/phaseW/part2"; TURT = ["AmvrakikosTurtles", "ReunionTurtles", "SouthernProvinceTurtles", "ZakynthosTurtles"]
BUCKETS = [("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6+", 6, 10 ** 9)]
bucket = lambda x: next(n for n, lo, hi in BUCKETS if lo <= x <= hi)
rows = []; states = []
for s in range(4):
    for e in (20, 30, 40):
        z = json.load(open(f"{PD}/merges_s{s}_ep{e}.json")); dn = z["datasets"]; states.append((s, e, z["N"]))
        assert len(z["merges"]) == z["N"]
        for m in z["merges"]: rows.append(dict(m, dataset=dn[m["ds"]], seed=s, epoch=e, bucket=bucket(m["small"])))
def agg(rs):
    n = len(rs); o = dict(N=n, outside_union=sum(1 for r in rs if not r["in_union"]), in_union_not_asked=sum(1 for r in rs if r["in_union"] and not r["asked"]), asked=sum(1 for r in rs if r["asked"]),
                          recovered_e40=sum(1 for r in rs if r["recovered_e40"]))
    o["outside_share"] = o["outside_union"] / n if n else None; o["recovered_share"] = o["recovered_e40"] / n if n else None
    return o
res = dict(states=states, total=agg(rows), by_dataset={}, by_bucket={}, by_dataset_bucket={}, turtles={}, by_state={})
for d in sorted({r["dataset"] for r in rows}): res["by_dataset"][d] = agg([r for r in rows if r["dataset"] == d])
for b, _, _ in BUCKETS: res["by_bucket"][b] = agg([r for r in rows if r["bucket"] == b])
for d in res["by_dataset"]:
    res["by_dataset_bucket"][d] = {b: agg([r for r in rows if r["dataset"] == d and r["bucket"] == b]) for b, _, _ in BUCKETS}
tr = [r for r in rows if r["dataset"] in TURT]
res["turtles"] = dict(pooled=agg(tr), by_bucket={b: agg([r for r in tr if r["bucket"] == b]) for b, _, _ in BUCKETS}, by_dataset={d: res["by_dataset"].get(d) for d in TURT},
                      by_state={f"s{s}_ep{e}": agg([r for r in tr if r["seed"] == s and r["epoch"] == e]) for s, e, _ in states})
res["nonturtle_pooled"] = agg([r for r in rows if r["dataset"] not in TURT])
macro = np.mean([v["outside_share"] for v in res["by_dataset"].values() if v["N"] > 0]); res["macro_outside_share_13_datasets"] = float(macro)
res["rule"] = dict(statement="CANDIDATE-LIMITED for turtles iff pooled turtle (4 datasets, 12 states) share of needed merges outside the union >= 30%", turtle_outside_share=res["turtles"]["pooled"]["outside_share"],
                   turtle_N=res["turtles"]["pooled"]["N"], verdict="CANDIDATE-LIMITED" if res["turtles"]["pooled"]["outside_share"] >= 0.30 else "NOT CANDIDATE-LIMITED")
# pairs of (needed merge) by whether the smaller unit is a singleton: share of outside-union merges that are singletons, all datasets and turtles
res["small_unit_share_of_outside"] = {"all": {b: (sum(1 for r in rows if r["bucket"] == b and not r["in_union"]) / max(1, res["total"]["outside_union"])) for b, _, _ in BUCKETS},
                                      "turtles": {b: (sum(1 for r in tr if r["bucket"] == b and not r["in_union"]) / max(1, res["turtles"]["pooled"]["outside_union"])) for b, _, _ in BUCKETS}}
json.dump(res, open(f"{PD}/part2_result.json", "w"), indent=1)
pc = lambda x: "-" if x is None else f"{100 * x:.1f}%"
L = ["| dataset | N | outside union | in union, not asked | asked | outside % | recovered by the epoch-40 labels % |", "|---|---|---|---|---|---|---|"]
for d, v in res["by_dataset"].items(): L.append(f"| {d}{' (turtle)' if d in TURT else ''} | {v['N']} | {v['outside_union']} | {v['in_union_not_asked']} | {v['asked']} | {pc(v['outside_share'])} | {pc(v['recovered_share'])} |")
t = res["total"]; L.append(f"| **all 13** | {t['N']} | {t['outside_union']} | {t['in_union_not_asked']} | {t['asked']} | {pc(t['outside_share'])} | {pc(t['recovered_share'])} |")
t = res["turtles"]["pooled"]; L.append(f"| **4 turtle datasets pooled** | {t['N']} | {t['outside_union']} | {t['in_union_not_asked']} | {t['asked']} | **{pc(t['outside_share'])}** | {pc(t['recovered_share'])} |")
L += ["", "| size of the smaller unit | all: N | outside % | recovered % | turtles: N | outside % | recovered % |", "|---|---|---|---|---|---|---|"]
for b, _, _ in BUCKETS:
    a, c = res["by_bucket"][b], res["turtles"]["by_bucket"][b]; L.append(f"| {b} | {a['N']} | {pc(a['outside_share'])} | {pc(a['recovered_share'])} | {c['N']} | {pc(c['outside_share'])} | {pc(c['recovered_share'])} |")
L += ["", "| turtle dataset x size bucket (N / outside %) | " + " | ".join(b for b, _, _ in BUCKETS) + " |", "|---|---|---|---|---|"]
for d in TURT: L.append(f"| {d} | " + " | ".join(f"{res['by_dataset_bucket'][d][b]['N']} / {pc(res['by_dataset_bucket'][d][b]['outside_share'])}" for b, _, _ in BUCKETS) + " |")
open(f"{PD}/part2_tables.md", "w").write("\n".join(L) + "\n"); print("\n".join(L)); print(json.dumps(res["rule"]))
