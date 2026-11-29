#!/usr/bin/env python3
"""calib_compare.py [--allow-partial] [-o REPORT]: ICE sq224 off calibration, DGX (phaseUB_dgx) vs airawat (phaseUB), seeds 0-3.
Read only on both run roots; writes only the report (default /bhallukah/dd25007/phaseUB_dgx/calib_ice_sq224_report.md).
Metrics as copy_report §4: macro = mean over the 13 datasets of eval/evaluation_metrics_<E>.json (mAP x100, R1 = Top-1),
cross-checked against eval_external.json macro_mAP (|diff| <= 1e-6); micro from eval_external.json.
Pass rule (fixed before the runs): |DGX mean - airawat mean| <= airawat seed SD (n = 4, ddof 1), for macro mAP and macro R1."""
import os, re, sys, json, glob, argparse, subprocess, datetime as dt
import numpy as np
from scipy import stats

AIR = "/bhallukah/dd25007/phaseUB/part1/ice/sq224/off"; DGX = "/bhallukah/dd25007/phaseUB_dgx/part1/ice/sq224/off"
BACKUP = os.environ.get("UB_BACKUP_ROOT", "/home/dd25007/research/phaseUB_dgx_ckpt") + "/part1/ice/sq224/off"
STATE = "/home/dd25007/dgx_setup/ub_dgx/queue_ice_sq224.json.state.json"
SEEDS = (0, 1, 2, 3)
NAMES = ["AmvrakikosTurtles", "CatIndividualImages", "Chicks4FreeID", "CowDataset", "DogFaceNet", "MPDD", "MultiCamCows2024", "PolarBearVidID",
         "PrimFace", "ReunionTurtles", "SeaStarReID2023", "SouthernProvinceTurtles", "ZakynthosTurtles"]      # order of dataset.csv["dataset"].unique() (post.log)
LOSSES = ("Loss_ccl", "Loss_hard_instance", "Loss_cam", "Loss_kl")


def ts(s): return dt.datetime.fromisoformat(s).timestamp()


def metrics(d):
    f = sorted(glob.glob(f"{d}/eval/evaluation_metrics_*.json"), key=lambda p: int(re.search(r"_(\d+)\.json", p).group(1)))[-1]
    e = json.load(open(f)); ext = json.load(open(f"{d}/eval_external.json"))
    assert len(e["mAP"]) == 13, f
    mac = dict(mAP=float(np.mean(e["mAP"])) * 100, R1=float(np.mean(e["Top-1 Accuracy"])), R5=float(np.mean(e["Top-5 Accuracy"])), R10=float(np.mean(e["Top-10 Accuracy"])))
    diff = abs(mac["mAP"] - ext["macro_mAP"])
    return dict(**mac, micro_mAP=ext["micro"]["mAP"] * 100, micro_R1=ext["micro"]["Top-1 Accuracy"], per_ds=[x * 100 for x in e["mAP"]],
                xcheck=diff, xcheck_ok=diff <= 1e-6, eval_file=os.path.basename(f), ckpt_epoch=ext.get("ckpt_epoch"))


def attempt_logs(d): return sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda p: int(re.search(r"attempt_(\d+)", p).group(1)))


def trajectory(d):
    cl, lo = {}, {}
    for f in attempt_logs(d):                       # later attempts overwrite earlier ones (a resumed epoch counts once, as last run)
        for l in open(f, errors="replace"):
            m = re.search(r"\[ub-labels\] epoch (\d+): mode \w+: (\d+) clusters, (\d+) un-clustered", l)
            if m: cl[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
            m = re.match(r"Epoch: \[(\d+)\]\[(\d+)/(\d+)\]", l)
            if m and m.group(2) == m.group(3): lo[int(m.group(1))] = [float(re.search(rf"{k} ([\d.]+)", l).group(1)) for k in LOSSES]
    return cl, lo


def wrapper_times(d):
    """train s = launch of the attempt that exited 0 -> its exit (sum over all main attempts = train_total), eval s = eval_external launch -> exit 0"""
    w = open(f"{d}/wrapper.log").read().splitlines(); r = dict(main_attempts=0, train_total_s=0.0, eval_s=None, backup=None)
    start = {}
    for l in w:
        t = l.split()[0]
        m = re.search(r"launch (attempt\d+:main|eval_external\(try \d+\))", l)
        if m: start[m.group(1)] = ts(t); r["main_attempts"] += "main" in m.group(1)
        m = re.search(r"(attempt\d+:main|eval_external\(try \d+\)) exit (-?\d+)", l)
        if m and m.group(1) in start:
            el = ts(t) - start[m.group(1)]
            if "main" in m.group(1): r["train_total_s"] += el
            elif m.group(2) == "0": r["eval_s"] = el
        if " backup " in l: r["backup"] = l.split(" backup ", 1)[1][:160]
    return r


def epoch_intervals(d):
    lab = {int(re.search(r"epoch(\d+)_", f).group(1)): os.path.getmtime(f) for f in glob.glob(f"{d}/labels/epoch*_labels_post.npy")}
    E = sorted(lab); return [lab[b] - lab[a] for a, b in zip(E, E[1:]) if b == a + 1 and lab[b] > lab[a]]


def sacct_elapsed(jobs):
    if not jobs: return 0.0, []
    out = subprocess.run(["sacct", "-n", "-X", "-P", "-j", ",".join(map(str, jobs)), "-o", "JobID,State,Elapsed,Partition"], capture_output=True, text=True).stdout.split("\n")
    tot, rows = 0.0, []
    for l in out:
        if not l.strip(): continue
        jid, st, el, part = l.split("|"); d_, _, hms = el.rpartition("-"); h, m, s = map(int, hms.split(":"))
        sec = (int(d_) if d_ else 0) * 86400 + h * 3600 + m * 60 + s; tot += sec; rows.append(f"{jid} {part} {st} {el}")
    return tot, rows


def msd(x): x = np.asarray(x, float); return x.mean(), (x.std(ddof=1) if len(x) > 1 else float("nan"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--allow-partial", action="store_true", help="report on the finished DGX seeds only (validation)"); ap.add_argument("-o", default="/bhallukah/dd25007/phaseUB_dgx/calib_ice_sq224_report.md")
    a = ap.parse_args()
    st_q = json.load(open(STATE)) if os.path.exists(STATE) else {}
    air = {s: metrics(f"{AIR}/s{s}") for s in SEEDS}
    dgx, chk = {}, []
    for s in SEEDS:
        d = f"{DGX}/s{s}"; done = open(f"{d}/run.done").read().strip() if os.path.exists(f"{d}/run.done") else None
        st = json.load(open(f"{d}/dgx_status.json")) if os.path.exists(f"{d}/dgx_status.json") else {}
        q = st_q.get(f"ice_sq224_off_s{s}", {}); wt = wrapper_times(d) if os.path.exists(f"{d}/wrapper.log") else {}
        el, rows = sacct_elapsed(q.get("jobs", []))
        bk = os.path.isdir(f"{BACKUP}/s{s}") and any(os.scandir(f"{BACKUP}/s{s}"))
        ok = done == "FINISHED" and os.path.exists(f"{d}/eval_external.json")
        chk.append(dict(seed=s, run_done=done, eval=os.path.exists(f"{d}/eval_external.json"), slice=st.get("slice"), jobs=q.get("jobs", []), resubmits=q.get("resubmits"),
                        slurm_restart=st.get("restart"), state=st.get("state"), stall=bool(st.get("stall")), backup_dir=bk, backup_line=wt.get("backup"),
                        main_attempts=wt.get("main_attempts"), sacct=rows, wall_s=el, train_s=wt.get("train_total_s"), eval_s=wt.get("eval_s"), epoch_iv=epoch_intervals(d), dir=d))
        if ok: dgx[s] = metrics(d)
    missing = [s for s in SEEDS if s not in dgx]
    if missing and not a.allow_partial: sys.exit(f"DGX seeds not finished: {missing} (use --allow-partial for a validation run)")
    S = sorted(dgx); L = []; P = L.append
    keys = [("mAP", "macro mAP"), ("R1", "macro R1"), ("R5", "macro R5"), ("R10", "macro R10"), ("micro_mAP", "micro mAP"), ("micro_R1", "micro R1")]
    am, asd = msd([air[s]["mAP"] for s in SEEDS]); ar, arsd = msd([air[s]["R1"] for s in SEEDS])
    dm = np.mean([dgx[s]["mAP"] for s in S]) if S else float("nan"); dr = np.mean([dgx[s]["R1"] for s in S]) if S else float("nan")
    pm, pr = abs(dm - am) <= asd, abs(dr - ar) <= arsd
    verdict = "PASS" if (pm and pr and not missing) else ("FAIL" if not missing else "INCOMPLETE")
    P(f"CALIBRATION: {verdict} (mAP Δ = {dm - am:+.2f} pp, limit ±{asd:.2f}; R1 Δ = {dr - ar:+.2f} pp, limit ±{arsd:.2f})" + (f"  [partial: DGX seeds {S} only]" if missing else ""))
    P(""); P(f"# ICE sq224 off calibration: DGX B200 vs airawat ({dt.datetime.now():%Y-%m-%d %H:%M} IST)")
    P(f"DGX `{DGX}/s0..s3`, airawat `{AIR}/s0..s3` (both read only). Pass rule fixed before the runs: |DGX mean − airawat mean| ≤ airawat seed SD (n = 4) for macro mAP and macro R1.")
    P(""); P("## 1. Run checks (DGX)")
    P("| seed | run.done | eval_external | slice | Slurm jobs (sacct) | re-submits | main attempts | STALL | backup | macro cross-check |"); P("|---|---|---|---|---|---|---|---|---|---|")
    for c in chk:
        x = dgx.get(c["seed"]); P(f"| s{c['seed']} | {c['run_done']} | {'yes' if c['eval'] else 'no'} | {c['slice']} | {'; '.join(c['sacct']) or '-'} | {c['resubmits']} | {c['main_attempts']} | {'YES' if c['stall'] else 'no'} | {'yes' if c['backup_dir'] else 'NO'} | {('ok, |Δ| = %.1e' % x['xcheck']) if x and x['xcheck_ok'] else ('FAIL %.1e' % x['xcheck'] if x else '-')} |")
    P(f"airawat cross-check (macro vs eval_external macro_mAP): " + ", ".join(f"s{s} {'ok' if air[s]['xcheck_ok'] else 'FAIL'} ({air[s]['xcheck']:.1e})" for s in SEEDS) + f"; eval files: " + ", ".join(f"s{s} {air[s]['eval_file']}" for s in SEEDS))
    P(""); P("## 2. Per seed")
    P("| seed | DGX slice | mAP | R1 | R5 | R10 | micro mAP | micro R1 | DGX wall h | airawat mAP / R1 (same seed) |"); P("|---|---|---|---|---|---|---|---|---|---|")
    for c in chk:
        s = c["seed"]; x = dgx.get(s)
        cells = " | ".join(f"{x[k]:.2f}" for k, _ in keys) if x else " | ".join("-" for _ in keys)
        P(f"| s{s} | {c['slice']} | {cells} | {c['wall_s'] / 3600:.2f} | {air[s]['mAP']:.2f} / {air[s]['R1']:.2f} |")
    P(""); P(f"## 3. Per machine (mean ± SD, n = 4{'; DGX n = %d' % len(S) if missing else ''})")
    P("| metric | airawat | DGX | Δ (DGX − airawat) | rule | Welch p | 95 % CI of Δ |"); P("|---|---|---|---|---|---|---|")
    for k, nm in keys:
        xa = [air[s][k] for s in SEEDS]; xd = [dgx[s][k] for s in S]; ma, sa = msd(xa)
        if len(xd) >= 2:
            md, sd = msd(xd); t = stats.ttest_ind(xd, xa, equal_var=False); va, vd = sa ** 2 / len(xa), sd ** 2 / len(xd)
            dof = (va + vd) ** 2 / (va ** 2 / (len(xa) - 1) + vd ** 2 / (len(xd) - 1)); hw = stats.t.ppf(0.975, dof) * np.sqrt(va + vd)
            pv, ci = f"{t.pvalue:.3f}", f"[{md - ma - hw:+.2f}, {md - ma + hw:+.2f}]"; dtxt = f"{md:.2f} ± {sd:.2f}"
        elif xd: md = xd[0]; pv = ci = "-"; dtxt = f"{md:.2f} (n=1)"
        else: md = float("nan"); pv = ci = "-"; dtxt = "-"
        rule = ("PASS" if abs(md - ma) <= sa else "FAIL") + f" (|Δ| ≤ {sa:.2f})" if k in ("mAP", "R1") else "info"
        P(f"| {nm} | {ma:.2f} ± {sa:.2f} | {dtxt} | {md - ma:+.2f} | {rule} | {pv} | {ci} |")
    P("Welch p and CI are for information only: n = 4 per machine gives low power, so a non-significant p is not evidence of equality.")
    P(""); P("## 4. Per dataset mAP (mean over seeds), sorted by |Δ|")
    P("| dataset | airawat | DGX | Δ | airawat seed SD |"); P("|---|---|---|---|---|")
    rows = []
    for i, n in enumerate(NAMES):
        xa = [air[s]["per_ds"][i] for s in SEEDS]; xd = [dgx[s]["per_ds"][i] for s in S]
        rows.append((n, np.mean(xa), np.mean(xd) if xd else float("nan"), np.std(xa, ddof=1)))
    for n, ma, md, sa in sorted(rows, key=lambda r: -abs(r[2] - r[1]) if r[2] == r[2] else 0):
        P(f"| {n} | {ma:.2f} | {md:.2f} | {md - ma:+.2f} | {sa:.2f} |")
    if S:
        d_ = np.array([r[2] - r[1] for r in rows]); top = sorted(rows, key=lambda r: -abs(r[2] - r[1]))[:3]
        share = sum(abs(r[2] - r[1]) for r in top) / max(1e-9, np.abs(d_).sum())
        P(f"Mean Δ over datasets {d_.mean():+.2f} pp (= macro Δ); {int((d_ > 0).sum())}/13 datasets up, {int((d_ < 0).sum())}/13 down; the 3 largest |Δ| ({', '.join(r[0] for r in top)}) carry {share * 100:.0f} % of the total |Δ|."
          f" {int(sum(abs(r[2] - r[1]) > r[3] for r in rows))}/13 datasets differ by more than their airawat seed SD.")
    P(""); P("## 5. Training trajectory (mean over seeds)")
    tr = {m: {s: trajectory(f"{(AIR if m == 'airawat' else DGX)}/s{s}") for s in (SEEDS if m == "airawat" else S)} for m in ("airawat", "DGX")}
    P("| epoch | airawat clusters | DGX clusters | airawat un-clustered | DGX un-clustered |"); P("|---|---|---|---|---|")
    for e in (0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 39):
        v = {m: [tr[m][s][0][e] for s in tr[m] if e in tr[m][s][0]] for m in tr}
        if not v["airawat"]: continue
        f = lambda m, j: f"{np.mean([x[j] for x in v[m]]):.1f}" if v[m] else "-"
        P(f"| {e} | {f('airawat', 0)} | {f('DGX', 0)} | {f('airawat', 1)} | {f('DGX', 1)} |")
    P(""); P("| losses (" + " / ".join(LOSSES) + ") | airawat | DGX |"); P("|---|---|---|")
    for lab, pick in (("epoch 0", lambda lo: lo.get(0)), ("last epoch", lambda lo: lo[max(lo)] if lo else None)):
        cell = {m: [pick(tr[m][s][1]) for s in tr[m] if pick(tr[m][s][1])] for m in tr}
        P(f"| {lab} | {' / '.join(f'{x:.3f}' for x in np.mean(cell['airawat'], 0))} | {' / '.join(f'{x:.3f}' for x in np.mean(cell['DGX'], 0)) if cell['DGX'] else '-'} |")
    lastE = {m: sorted({max(tr[m][s][1]) for s in tr[m] if tr[m][s][1]}) for m in tr}
    P(f"Last epoch index found: airawat {lastE['airawat']}, DGX {lastE['DGX']}.")
    P(""); P("## 6. Timing (DGX)")
    by = {}
    for c in chk: by.setdefault(c["slice"], []).extend(c["epoch_iv"])
    P("| slice | seeds | epoch interval median s (labels e → e+1) | IQR s |"); P("|---|---|---|---|")
    for sl, iv in sorted(by.items(), key=lambda x: str(x[0])):
        if iv: P(f"| {sl} | {', '.join('s%d' % c['seed'] for c in chk if c['slice'] == sl)} | {np.median(iv):.0f} | {np.percentile(iv, 25):.0f}–{np.percentile(iv, 75):.0f} |")
    P("| seed | slice | train s (all main attempts) | eval s | total Slurm elapsed h (all jobs) |"); P("|---|---|---|---|---|")
    for c in chk: P(f"| s{c['seed']} | {c['slice']} | {c['train_s'] or 0:.0f} | {c['eval_s'] if c['eval_s'] is None else round(c['eval_s'])} | {c['wall_s'] / 3600:.2f} |")
    aw = [wrapper_times(f"{AIR}/s{s}") for s in SEEDS]
    P("airawat for reference: main attempts per seed " + ", ".join(f"s{s} {w['main_attempts']}" for s, w in zip(SEEDS, aw)) + "; eval s " + ", ".join(f"s{s} {w['eval_s'] if w['eval_s'] is None else round(w['eval_s'])}" for s, w in zip(SEEDS, aw)) + ".")
    P(""); P("## 7. Caveats")
    P(f"- The 4 DGX seeds ran on {len(set(c['slice'] for c in chk))} slice types ({', '.join('s%d %s' % (c['seed'], c['slice']) for c in chk)}): a slice effect is confounded with seed, and n per slice is 1–2.")
    P("- airawat runs had many OOM-kill resumes (main attempts above); each resume restarts the epoch from resume_latest.pth, which changes the RNG stream. DGX runs had (almost) none: see §1.")
    P("- Start method differs: airawat DataLoader workers use forkserver, DGX uses fork (UB_MP_START=fork). Worker seeding comes from the DataLoader, so no numeric effect is expected, but it is a difference.")
    P("- s2 on the DGX was cancelled once at epoch 1 (owner decision, full slot freed for diagnostics) and restarted from epoch 0 with no resume point, so its counted run is one clean start.")
    P("- Different hardware and CUDA builds (B200 + torch 2.7.0+cu128 vs airawat's GPUs/build): bitwise parity is not expected; the comparison is distributional.")
    txt = "\n".join(L) + "\n"
    if not missing:
        tmp = a.o + ".tmp"; open(tmp, "w").write(txt); os.replace(tmp, a.o)
    print(txt)


if __name__ == "__main__":
    main()
