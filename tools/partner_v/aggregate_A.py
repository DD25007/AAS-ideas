"""Part A aggregation (CPU): the pre-registered rule applied mechanically to /bhallukah/dd25007/phaseV/simA/s*_ep*.json (+ r1_s*.json).  Writes simA_summary.json and simA_tables.md.
VIABLE iff (merges_view - merges_c) >= 0.90 * (merges_dino - merges_c) pooled over the 12 states AND merges_view >= merges_c on >= 10/12 states.  If merges_dino - merges_c <= 0 nobody is VIABLE.
Nomination: lowest peak memory among VIABLE label-free views (f is not label-free)."""
import json, glob, os, sys
import numpy as np
PV = "/bhallukah/dd25007/phaseV"; ST = [(s, e) for s in range(4) for e in (20, 30, 40)]
ARMS = ["dino", "a", "b", "d", "e", "f", "c"]
NAME = dict(dino="DINOv2-L CLS (upper control)", a="(a) ImageNet R50 IMAGENET1K_V1 @224 (idea-2 cache)", b="(b) osnet_x1_0_imagenet", d="(d) DINOv2-S/14 CLS", e="(e) DINOv2-B/14 CLS", f="(f) MiewID-msv3 @440 (idea-2 cache)", c="(c) no second view (memory bank only; lower control)")
LABEL_FREE = dict(dino=True, a=True, b=True, d=True, e=True, f=False, c=True)
R = {st: json.load(open(f"{PV}/simA/s{st[0]}_ep{st[1]}.json")) for st in ST}
out = dict(checks={f"s{s}_ep{e}": R[(s, e)]["checks"] for s, e in ST}, per_state={}, pooled={}, verdict={}, per_dataset={}, seastar={})
for a in ARMS:
    out["per_state"][a] = {f"s{s}_ep{e}": dict(merges=R[(s, e)]["arms"][a]["merges_recovered"], macro_pair_recovery=R[(s, e)]["arms"][a]["macro_pair_recovery"], wrong_joins=R[(s, e)]["arms"][a]["wrong_joins"],
                                                 n_candidates=R[(s, e)]["arms"][a]["n_candidates"], questions=R[(s, e)]["arms"][a]["n_questions"], same=R[(s, e)]["arms"][a]["same"]) for s, e in ST}
    m = np.array([R[st]["arms"][a]["merges_recovered"] for st in ST]); p = np.array([R[st]["arms"][a]["macro_pair_recovery"] for st in ST])
    out["pooled"][a] = dict(merges=int(m.sum()), merges_by_epoch={str(e): int(sum(R[(s, e)]["arms"][a]["merges_recovered"] for s in range(4))) for e in (20, 30, 40)}, macro_pair_recovery_mean=float(p.mean()),
                            wrong_joins=int(sum(R[st]["arms"][a]["wrong_joins"] for st in ST)))
mc, md = out["pooled"]["c"]["merges"], out["pooled"]["dino"]["merges"]; gap = md - mc
for a in ARMS:
    if a in ("dino", "c"): continue
    m = out["pooled"][a]["merges"]; n_ge = int(sum(R[st]["arms"][a]["merges_recovered"] >= R[st]["arms"]["c"]["merges_recovered"] for st in ST))
    frac = (m - mc) / gap if gap > 0 else float("nan")
    out["verdict"][a] = dict(merges=m, minus_c=m - mc, share_of_dino_gain=frac, needed=0.9 * gap, pooled_ok=bool(gap > 0 and (m - mc) >= 0.9 * gap), states_ge_c=n_ge, states_ok=bool(n_ge >= 10),
                             viable=bool(gap > 0 and (m - mc) >= 0.9 * gap and n_ge >= 10), label_free=LABEL_FREE[a])
out["dino_minus_c"] = int(gap)
# per dataset (merges recovered pooled over the 12 states) and the SeaStar share
dsn = sorted(R[ST[0]]["arms"]["dino"]["per_dataset"].keys())
for a in ARMS:
    out["per_dataset"][a] = {d: int(sum(R[st]["arms"][a]["per_dataset"][d]["merges_recovered"] for st in ST)) for d in dsn}
    q = {d: int(sum(R[st]["arms"][a]["questions_by_dataset"].get(d, 0) for st in ST)) for d in dsn}
    tot_m = sum(out["per_dataset"][a].values()); tot_q = sum(q.values())
    out["seastar"][a] = dict(merges=out["per_dataset"][a]["SeaStarReID2023"], merge_share=out["per_dataset"][a]["SeaStarReID2023"] / tot_m if tot_m else None, questions=q["SeaStarReID2023"], question_share=q["SeaStarReID2023"] / tot_q)
    out["per_dataset"][a + "_questions"] = q
# bookkeeping of the views
meta = {}
for a, fn in dict(dino="dino.npy.json", b="b.npy.json", d="dinos.npy.json", e="dinob.npy.json").items():
    j = json.load(open(f"{PV}/views/{fn}")); meta[a] = dict(params=j["params"], peak_torch_alloc_gib=j["torch_max_memory_allocated_gib"], peak_smi_mib=j["nvidia_smi_process_peak_mib"], wall_s=j["wall_s"], gpu_fwd_img_s=j["gpu_forward_images_per_s"], cache_mib=j["cache_bytes"] / 2**20, n_images=j["shape"][0], gpu=j["gpu"])
if os.path.exists(f"{PV}/views/in224_limit2048.npy.json"):
    j = json.load(open(f"{PV}/views/in224_limit2048.npy.json")); meta["a"] = dict(params=j["params"], peak_torch_alloc_gib=j["torch_max_memory_allocated_gib"], peak_smi_mib=j["nvidia_smi_process_peak_mib"], wall_s=j["wall_s"] * 20565 / 2048, wall_s_note="extrapolated from the first 2,048 images", gpu_fwd_img_s=j["gpu_forward_images_per_s"], cache_mib=168468608 / 2**20, n_images=20565, gpu=j["gpu"])
    x = np.load(f"{PV}/views/in224_limit2048.npy"); c = np.load("/bhallukah/dd25007/HITL-ReID-idea2-outputs/b10/views/in.npy")[:2048]
    meta["a"]["consistency_vs_idea2_cache_first2048"] = dict(max_abs_diff=float(np.abs(x - c).max()), min_row_cos=float((x * c).sum(1).min()))
meta["f"] = dict(params=None, peak_torch_alloc_gib=None, peak_smi_mib=None, wall_s=None, cache_mib=177023648 / 2**20, note="idea-2 cache; extraction memory/time not recorded and not measured here")
out["view_meta"] = meta
# R1
R1 = {s: json.load(open(f"{PV}/simA/r1_s{s}.json")) for s in range(4) if os.path.exists(f"{PV}/simA/r1_s{s}.json")}
if R1:
    out["r1"] = {a: dict(merges=int(sum(R1[s]["arms"][a]["merges_recovered"] for s in R1)), per_seed=[R1[s]["arms"][a]["merges_recovered"] for s in sorted(R1)], macro_pair_recovery_mean=float(np.mean([R1[s]["arms"][a]["macro_pair_recovery"] for s in R1]))) for a in ARMS}
    out["r1_checks"] = {f"s{s}": R1[s]["checks"] for s in R1}
    c1, d1 = out["r1"]["c"]["merges"], out["r1"]["dino"]["merges"]
    for a in ARMS: out["r1"][a]["share_of_dino_gain"] = (out["r1"][a]["merges"] - c1) / (d1 - c1) if d1 > c1 else None
# nomination
via = [a for a, v in out["verdict"].items() if v["viable"] and v["label_free"]]
def peak(a): return meta.get(a, {}).get("peak_torch_alloc_gib")
out["viable"] = via; out["nominated"] = None; out["nomination_note"] = "no VIABLE label-free view" if not via else None
if via:
    known = [a for a in via if peak(a) is not None]
    if len(known) < len(via): out["nomination_note"] = f"views without a measured peak: {[a for a in via if peak(a) is None]}"
    out["nominated"] = min(known, key=peak) if known else None
out["prediction_a_not_viable_held"] = bool(not out["verdict"]["a"]["viable"])
json.dump(out, open(f"{PV}/simA_summary.json", "w"), indent=1)
# tables
L = ["| view | label-free? | params | peak GiB (torch alloc / nvidia-smi) | extraction time | merges (12 states) | minus (c) | share of DINOv2-L gain | states ≥ (c) | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
for a in ARMS:
    m = meta.get(a, {}); v = out["verdict"].get(a)
    pk = "n/a (control: no view)" if a == "c" else ("not measured" if m.get("peak_torch_alloc_gib") is None else f"{m['peak_torch_alloc_gib']:.2f} / {m['peak_smi_mib'] / 1024:.2f}")
    tm = "–" if a == "c" else ("not measured" if m.get("wall_s") is None else f"{m['wall_s']:.0f} s" + (" (extrapolated)" if a == "a" else ""))
    pa = "–" if a == "c" else (f"{m['params'] / 1e6:.1f} M" if m.get("params") else "not measured")
    ver = "upper control" if a == "dino" else "lower control" if a == "c" else (("VIABLE" if v["viable"] else "NOT VIABLE") + ("" if v["label_free"] else " (not label-free: cannot be nominated)"))
    sh = "" if v is None else "%.3f" % v["share_of_dino_gain"]; ng = "" if v is None else v["states_ge_c"]
    L.append(f"| {NAME[a]} | {'yes' if LABEL_FREE[a] else 'NO'} | {pa} | {pk} | {tm} | {out['pooled'][a]['merges']} | {out['pooled'][a]['merges'] - mc:+d} | {sh} | {ng} | {ver} |")
L += ["", "Merges recovered per epoch (sum over 4 seeds) / macro pair recovery (mean of 12 states) / wrong joins (sum):", "", "| view | ep 20 | ep 30 | ep 40 | macro pair recovery | wrong joins |", "|---|---|---|---|---|---|"]
for a in ARMS: L.append(f"| {a} | " + " | ".join(str(out["pooled"][a]["merges_by_epoch"][str(e)]) for e in (20, 30, 40)) + f" | {out['pooled'][a]['macro_pair_recovery_mean']:.4f} | {out['pooled'][a]['wrong_joins']} |")
L += ["", "Per dataset, merges recovered (sum over the 12 states):", "", "| dataset | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
for d in dsn: L.append(f"| {d} | " + " | ".join(str(out["per_dataset"][a][d]) for a in ARMS) + " |")
L += ["", "SeaStarReID2023 share (pooled over the 12 states):", "", "| view | SeaStar merges | share of merges | SeaStar questions | share of questions |", "|---|---|---|---|---|"]
for a in ARMS: s_ = out["seastar"][a]; L.append(f"| {a} | {s_['merges']} | {s_['merge_share']:.3f} | {s_['questions']} | {s_['question_share']:.3f} |")
if R1:
    L += ["", "R1 (epoch-10 state, float16 bank, warm-up order; 4 seeds; descriptive, not part of the rule):", "", "| view | merges (4 seeds) | per seed | macro pair recovery | share of DINOv2-L gain over (c) |", "|---|---|---|---|---|"]
    for a in ARMS:
        r = out["r1"][a]; sg = "" if r["share_of_dino_gain"] is None else "%.3f" % r["share_of_dino_gain"]; L.append(f"| {a} | {r['merges']} | {r['per_seed']} | {r['macro_pair_recovery_mean']:.4f} | {sg} |")
open(f"{PV}/simA_tables.md", "w").write("\n".join(L)); print("\n".join(L)); print("viable:", via, "nominated:", out["nominated"], "prediction (a) NOT VIABLE held:", out["prediction_a_not_viable_held"])
