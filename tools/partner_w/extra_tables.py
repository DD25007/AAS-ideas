"""Phase W results: descriptive tables for the report (not preregistered unless stated).  usage: extra_tables.py -> /bhallukah/dd25007/phaseW/w_extra.json + w_extra.md"""
import glob, importlib.util, json, os, re, itertools, collections
import numpy as np
def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
E2 = _load("eval_d2", "/storage/dd25007/AAS-ideas/tools/partner_d2/evaluate.py")
PW = "/bhallukah/dd25007/phaseW"; E1 = "/bhallukah/dd25007/phaseE1/runs/M_FU"; S = range(4); ARMS = ["E", "Q15", "Q30"]; TURT = E2.TURTLES
R = json.load(open(f"{PW}/w_result.json")); C0 = json.load(open(E2.C0_TABLE))
T = {"C0": {s: dict(mAP=C0[f"C0_s{s}"]["mAP"], micro=C0[f"C0_s{s}"]["micro"]) for s in S}, "M_FU": {s: E2.final_table(f"{E1}/s{s}") for s in S}}
for a in ARMS: T[a] = {s: E2.final_table(f"{PW}/runs/{a}/s{s}") for s in S}
ds = sorted(T["C0"][0]["mAP"]); NAMES = ["C0", "M_FU"] + ARMS
mean_ds = {n: {k: 100 * float(np.mean([T[n][s]["mAP"][k] for s in S])) for k in ds} for n in NAMES}
sd_ds = {n: {k: 100 * float(np.std([T[n][s]["mAP"][k] for s in S], ddof=1)) for k in ds} for n in NAMES}
micro = {n: [100 * T[n][s]["micro"] for s in S] for n in NAMES}
L = []
L += ["| dataset | C0 | M_FU | E | Q15 | Q30 | E - M_FU | Q15 - M_FU | Q30 - M_FU | Q30 sd |", "|---|---|---|---|---|---|---|---|---|---|"]
for k in ds: L.append(f"| {k}{' (turtle)' if k in TURT else ''} | " + " | ".join(f"{mean_ds[n][k]:.2f}" for n in NAMES) + " | " + " | ".join(f"{mean_ds[a][k]-mean_ds['M_FU'][k]:+.2f}" for a in ARMS) + f" | {sd_ds['Q30'][k]:.2f} |")
mac = {n: float(np.mean(list(mean_ds[n].values()))) for n in NAMES}
L.append("| **macro (13)** | " + " | ".join(f"{mac[n]:.2f}" for n in NAMES) + " | " + " | ".join(f"{mac[a]-mac['M_FU']:+.2f}" for a in ARMS) + " | |")
tur = {n: float(np.mean([mean_ds[n][k] for k in TURT])) for n in NAMES}; big = {n: float(np.mean([mean_ds[n][k] for k in ds if k not in TURT])) for n in NAMES}
L.append("| turtles (4) mean | " + " | ".join(f"{tur[n]:.2f}" for n in NAMES) + " | " + " | ".join(f"{tur[a]-tur['M_FU']:+.2f}" for a in ARMS) + " | |")
L.append("| other 9 datasets mean | " + " | ".join(f"{big[n]:.2f}" for n in NAMES) + " | " + " | ".join(f"{big[a]-big['M_FU']:+.2f}" for a in ARMS) + " | |")
L.append("| micro (mean of 4 seeds) | " + " | ".join(f"{np.mean(micro[n]):.2f}" for n in NAMES) + " | " + " | ".join(f"{np.mean(micro[a])-np.mean(micro['M_FU']):+.2f}" for a in ARMS) + " | |")
tab_ds = "\n".join(L)
# descriptive paired tests on per-seed macro (NOT preregistered)
mm = {n: [100 * float(np.mean([T[n][s]["mAP"][k] for k in ds])) for s in S] for n in NAMES}
def paired(a, b):
    d = np.array(mm[a]) - np.array(mm[b]); m, sd = d.mean(), d.std(ddof=1); t = m / (sd / 2); 
    # exact two-sided sign-flip test on the 4 paired differences (min p = 2/16 = 0.125) and a t-test p (df 3) via the t distribution
    flips = [abs(np.mean(d * np.array(sg))) for sg in itertools.product([1, -1], repeat=4)]; pf = float(np.mean([f >= abs(m) - 1e-12 for f in flips]))
    from math import atan, sqrt, pi
    # t-distribution df=3 closed form two-sided p
    x = abs(t); p_t = 1 - (2 / pi) * (atan(x / sqrt(3)) + (x * sqrt(3)) / (3 + x * x))
    return dict(mean=float(m), sd=float(sd), t=float(t), p_t_df3=float(p_t), p_signflip=pf, n_positive=int((d > 0).sum()))
PT = {f"{a}_vs_M_FU": paired(a, "M_FU") for a in ARMS}; PT["Q30_vs_Q15"] = paired("Q30", "Q15"); PT["Q15_vs_E"] = paired("Q15", "E")
perm = {k: E2.perm_p(mm[a], mm[b])[0] for k, (a, b) in {"Q30_vs_Q15": ("Q30", "Q15"), "Q15_vs_E": ("Q15", "E"), "Q30_vs_E": ("Q30", "E")}.items()}
# rounds: asked / same per round per arm, pooled over seeds; M_FU from E1 logs
def rounds_e1(s):
    out = {}
    for l in open(sorted(glob.glob(f"{E1}/s{s}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0]))[-1], errors="replace"):
        if "[merge-queries] " in l: m = json.loads(l.split("[merge-queries] ", 1)[1]); out[m["epoch"]] = (m["asked"], m["same"], m.get("units_before"), m.get("units_after"))
    return [out[e] for e in sorted(out)]
RD = {"M_FU": {s: rounds_e1(s) for s in S}}
for a in ARMS: RD[a] = {s: [(x["asked"], x["same"], x["units_before"], x["units_after"]) for x in R["arms"][a]["rounds"][str(s)]["rounds"]] for s in S}
L = ["| arm | round (epoch) | questions (4 seeds) | same | same-rate | units merged away (before - after, sum) |", "|---|---|---|---|---|---|"]
for a in ["M_FU"] + ARMS:
    eps = [10, 20, 30, 40] if a != "E" else [0, 5, 10, 15]
    for r in range(4):
        q = sum(RD[a][s][r][0] for s in S); sm = sum(RD[a][s][r][1] for s in S); mg = sum(RD[a][s][r][2] - RD[a][s][r][3] for s in S)
        L.append(f"| {a} | {r+1} ({eps[r]}) | {q} | {sm} | {100*sm/q:.1f}% | {mg} |")
    q = sum(RD[a][s][r][0] for s in S for r in range(4)); sm = sum(RD[a][s][r][1] for s in S for r in range(4)); mg = sum(RD[a][s][r][2] - RD[a][s][r][3] for s in S for r in range(4))
    L.append(f"| **{a}** | all | {q} | {sm} | {100*sm/q:.1f}% | {mg} |")
tab_rd = "\n".join(L)
# where the questions went (share by dataset, pooled over seeds and rounds)
def qshare(path_fn):
    c = collections.Counter(); tot = 0
    for s in S:
        for f in sorted(glob.glob(path_fn(s) + "/merge_fuse/questions_epoch*.jsonl")):
            for l in open(f): q = json.loads(l); c[q["dataset"]] += 1; tot += 1
    return c, tot
QS = {"M_FU": qshare(lambda s: f"{E1}/s{s}/logs")}
for a in ARMS: QS[a] = qshare(lambda s, a=a: f"{PW}/runs/{a}/s{s}/logs")
L = ["| dataset | M_FU | E | Q15 | Q30 |", "|---|---|---|---|---|"]
for k in sorted(ds, key=lambda k: -QS["Q30"][0][k]): L.append(f"| {k}{' (turtle)' if k in TURT else ''} | " + " | ".join(f"{100*QS[n][0][k]/QS[n][1]:.1f}%" for n in ["M_FU"] + ARMS) + " |")
L.append("| total questions | " + " | ".join(str(QS[n][1]) for n in ["M_FU"] + ARMS) + " |")
tab_q = "\n".join(L)
# pairs: total, ConSam part, merge part, headroom; resumed or not
att = {a: {s: R["arms"][a]["checks"][str(s)]["attempts"] for s in S} for a in ARMS}
L = ["| arm | seed | pairs used | cap | unspent | merge questions | ConSam pairs | attempts (1 = uninterrupted) | macro |", "|---|---|---|---|---|---|---|---|---|"]
P1 = {s: E2.records_from_logs(f"{E1}/s{s}")["cycles"][-1]["consumed_total"] for s in S}
for s in S: L.append(f"| M_FU | {s} | {P1[s]} | {E2.C0_TOTAL[s]} | {E2.C0_TOTAL[s]-P1[s]} | 5000 | {P1[s]-5000} | 1 | {mm['M_FU'][s]:.3f} |")
for a in ARMS:
    for s in S:
        u = R["arms"][a]["pairs_used"][str(s)]; Q = R["arms"][a]["rounds"][str(s)]["Q"]
        L.append(f"| {a} | {s} | {u} | {E2.C0_TOTAL[s]} | {E2.C0_TOTAL[s]-u} | {Q} | {u-Q} | {att[a][s]} | {mm[a][s]:.3f} |")
tab_p = "\n".join(L)
# uninterrupted vs resumed (descriptive)
UN = {a: dict(unint=[mm[a][s] for s in S if att[a][s] == 1], resumed=[mm[a][s] for s in S if att[a][s] > 1]) for a in ARMS}
res = dict(per_dataset=dict(mean=mean_ds, sd=sd_ds), macro=mac, turtle_mean=tur, other_mean=big, micro=micro, paired_descriptive=PT, perm_p_between_arms=perm, rounds={a: RD[a] for a in RD}, qshare={n: dict(QS[n][0]) for n in QS},
           uninterrupted_vs_resumed=UN, per_seed_macro=mm)
json.dump(res, open(f"{PW}/w_extra.json", "w"), indent=1, default=float)
open(f"{PW}/w_extra.md", "w").write("## per dataset\n" + tab_ds + "\n\n## rounds\n" + tab_rd + "\n\n## questions by dataset\n" + tab_q + "\n\n## pairs\n" + tab_p + "\n")
print(tab_ds); print(); print(tab_rd); print(); print(tab_q); print(); print(tab_p); print(); print(json.dumps(PT, indent=1)); print(perm); print(json.dumps(UN))
