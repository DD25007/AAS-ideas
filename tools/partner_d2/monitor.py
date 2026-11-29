"""D2.2 monitoring of the M_orc runs (no GPU).  Regenerates reports/phaseD2_monitor.md and prints KILL flags.
usage: monitor.py [--runs-dir /bhallukah/dd25007/phaseD2/runs/M_orc] [--out reports/phaseD2_monitor.md]

Per seed and AL cycle (epoch 10/20/30/40, once logs/resume_epoch{E}.pth exists): the merge answers are the tail of ml_pairs/cl_pairs of that resume file (the merge
step appends after ConSam's selection), checked as in gate2_check.py: within-dataset, no self-pair, not implied by the earlier ML/CL (union-find over earlier ML,
earlier CL between components), not previously asked, no duplicates among the cycle's merge questions.  Also consumed_total vs the seed's cap (the C0 same-seed total),
and macro mAP at the evals after epochs 9/19/29/39 next to C0 of the same seed (monitoring only).
KILL conditions (owner's list): self-pair, implied or repeated pair; consumed_total > cap; merge count != 1250 without the candidates being exhausted.
Cross-dataset questions are logged, not a kill reason."""
import argparse, glob, json, os, re, sys, collections
import numpy as np
sys.path.insert(0, "/storage/dd25007/AAS-ideas")
import torch

CAP = {0: 67358, 1: 68413, 2: 66129, 3: 67358}
C0R = "/bhallukah/dd25007/phaseA/tar_idea1/idea1_archive_20261004/idea-1/runs/C0_consam_det"
C0_LOGS = {0: sorted(glob.glob(f"{C0R}/attempt_*.log")) + ["/bhallukah/dd25007/AAS-ideas-out/P2b_full_gate/logs/log.txt"],
           **{s: sorted(glob.glob(f"{C0R}/s{s}/attempt_*.log")) for s in (1, 2, 3)}}
rowre = re.compile(r"^([A-Za-z0-9]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+),([\d.]+),([\d.]+),([\d.]+),([\d.]+),([\d.]+),([\d.]+)\s*$")
fin = re.compile(r"Finished epoch\s+(\d+)")


def eval_macro(files):
    """{epoch: (macro mAP over the 13 datasets, micro 'combined' mAP)} from the 14-row table that precedes each 'Finished epoch N' line"""
    out = {}
    for f in files:
        cur, pend = [], None
        for line in open(f, errors="replace"):
            line = re.sub(r"^\d{4}-\d\d-\d\dT[\d:+]+ ", "", line)
            m = rowre.match(line)
            if m and m.group(1) not in ("mean", "std"):
                cur.append((m.group(1), float(m.group(6))))
            elif line.startswith("mean,"):
                if len(cur) == 14 and cur[0][0] == "combined":
                    pend = (float(np.mean([v for _, v in cur[1:]])), cur[0][1])
                cur = []
            else:
                mm = fin.search(line)
                if mm and pend is not None:
                    out[int(mm.group(1))] = pend; pend = None
    return out


def tagged(log):
    """[(cap-line epoch, merge-queries json)] -- each merge line belongs to the preceding [human-pair-cap] line"""
    ep, res = None, []
    for l in log.splitlines():
        if "[human-pair-cap] " in l: ep = json.loads(l.split("[human-pair-cap] ", 1)[1])["epoch"]
        elif "[merge-queries] " in l: res.append((ep, json.loads(l.split("[merge-queries] ", 1)[1])))
    return res


def after_merge(log):
    out = {}
    for l in log.splitlines():
        if "[record] " in l and '"after_merge"' in l:
            r = json.loads(l.split("[record] ", 1)[1]); out[r["epoch"]] = r
    return out


def cap_lines(log):
    out = {}
    for l in log.splitlines():
        if "[human-pair-cap] " in l:
            r = json.loads(l.split("[human-pair-cap] ", 1)[1]); out[r["epoch"]] = r
    return out


def validity(state, ns, nd, dset, pid):
    st = torch.load(state, map_location="cpu", weights_only=False)
    ml = [tuple(map(int, p)) for p in st["ml_pairs"]]; cl = [tuple(map(int, p)) for p in st["cl_pairs"]]
    ans = [(a, b, True) for a, b in ml[len(ml) - ns:]] + [(a, b, False) for a, b in cl[len(cl) - nd:]]
    pre_ml, pre_cl = ml[:len(ml) - ns], cl[:len(cl) - nd]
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
    c = collections.Counter()
    for a, b, same in ans:
        c["self_pair"] += int(a == b); c["cross_dataset"] += int(dset[a] != dset[b])
        ra, rb = find(a), find(b)
        c["implied"] += int(ra == rb) + int((min(ra, rb), max(ra, rb)) in blocks)
        c["repeated"] += int(frozenset((a, b)) in prior)
        c["matches_GT"] += int((pid[a] == pid[b]) == same)
    c["repeated"] += len(ans) - len({frozenset((a, b)) for a, b, _ in ans})
    c["n_tail"] = len(ans)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="/bhallukah/dd25007/phaseD2/runs/M_orc")
    ap.add_argument("--out", default="/storage/dd25007/AAS-ideas/reports/phaseD2_monitor.md")
    a = ap.parse_args()
    pool = np.load("/storage/dd25007/AAS-ideas/tools/fragment_sim/data/pool.npz"); dset, pid = pool["dset"], pool["pid"]
    rows, kills, maprows = [], [], []
    for s in range(4):
        d = f"{a.runs_dir}/s{s}"
        files = sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0]))
        if not files: continue
        log = "\n".join(open(f, errors="replace").read() for f in files)
        mq = {}
        for ep, m in tagged(log): mq[ep] = m                           # last occurrence wins (a resumed segment replays its cycle)
        am, cp = after_merge(log), cap_lines(log)
        for E in (10, 20, 30, 40):
            st = f"{d}/logs/resume_epoch{E}.pth"
            if not os.path.exists(st) or E not in mq or E not in am: continue
            m, r = mq[E], am[E]
            v = validity(st, m["same"], m["different"], dset, pid)
            consumed = r["consumed_total"]; cap = CAP[s]
            flags = []
            if v["self_pair"] or v["implied"] or v["repeated"]: flags.append("INVALID-PAIR")
            if consumed > cap: flags.append("OVER-CAP")
            if m["asked"] != 1250: flags.append("MERGE!=1250")
            if v["n_tail"] != m["asked"]: flags.append("TAIL!=ASKED")
            if flags: kills.append((s, E, flags))
            rows.append((s, E, m["asked"], m["same"], m["different"], v["cross_dataset"], v["self_pair"], v["implied"], v["repeated"], v["matches_GT"],
                         consumed, cap, cp[E]["cap_binds"], r.get("shortfall"), m["units_before"], m["units_after"], m["candidate_pairs"], ",".join(flags) or "-"))
        mo = eval_macro(files); c0 = eval_macro(C0_LOGS[s])
        for E in (9, 19, 29, 39):
            if E in mo or E in c0:
                maprows.append((s, E, mo.get(E), c0.get(E)))
    L = ["# Phase D2.2 monitor (auto-generated by tools/partner_d2/monitor.py; regenerated on every call, no decision is taken from it)", "",
         "## Merge questions per seed and AL cycle", "",
         "| seed | epoch | asked | same | diff | cross-dataset | self | implied | repeated | answer==GT | consumed_total | cap | budget lowered by cap | units before→after | candidate pairs | flags |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (s, E, ask, sm, df, cr, sf, im, rp, gt, cons, cap, cb, sh, ub, ua, cand, fl) in rows:
        L.append(f"| {s} | {E} | {ask} | {sm} | {df} | {cr} | {sf} | {im} | {rp} | {gt} | {cons} | {cap} | {cb} | {ub}→{ua} | {cand} | {fl} |")
    L += ["", "`budget lowered by cap` is the `cap_binds` field of `[human-pair-cap]`: the ConSam budget of this cycle was reduced to keep consumed + reserved merge questions within the cap "
          "(it is not a count of pairs cut). `implied` counts a question whose endpoints were already in one ML component or separated by an earlier CL between the two components.", "",
          "## Macro mAP at the evals after epochs 9/19/29/39 (M_orc vs C0, same seed; monitoring only)", "",
          "| seed | eval after epoch | M_orc macro | C0 macro | diff (pp) |", "|---|---|---|---|---|"]
    f = lambda t: "n/a" if t is None else f"{100 * t[0]:.2f}"
    for s, E, mo, c0 in maprows:
        dd = "n/a" if (mo is None or c0 is None) else f"{100 * (mo[0] - c0[0]):+.2f}"
        L.append(f"| {s} | {E} | {f(mo)} | {f(c0)} | {dd} |")
    L += ["", "## KILL flags", ""] + ([f"- seed {s} epoch {E}: {fl}" for s, E, fl in kills] or ["none"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    if kills: sys.exit(3)


if __name__ == "__main__":
    main()
