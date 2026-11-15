"""Phase Q: the budget arithmetic and flags of the arms M_FU and Q30 for any train-seed (reports/phaseQ_prereg.md "Runs"; same arithmetic as tools/partner_w/plan.py).
N_s = the pairs C0 asks for seed s = consumed_total of the last cycle record in C0's own run logs (the human-pair cap).  Integer arithmetic only (round_half_up(x) = floor(x + 1/2)).
  M_FU: Q = 5,000 (E1's), 4 rounds of 1,250 at the AL cycles 10/20/30/40, default warm-up 1,250 and refit 250, cut 5,000, cap N_s.
  Q30 : Q = round_half_up(0.30 N_s); rounds Q//4 (+1 for the first Q%4 rounds) at 10/20/30/40; warm-up = the first round (prompt: "warm-up = first round"; = round_half_up(Q/4) in every Phase W case);
        refit every round_half_up(0.05 Q); cut = Q; cap = N_s.
usage: plan.py flags <M_FU|Q30> <seed> <outdir>     prints the flag string (without --merge-queries / --merge-state-dir / --logs-dir, which run_job.sh adds) and writes <outdir>/plan.json
       plan.py table [--seeds 4 5 6 7]              prints the plan of both arms for the seeds whose C0 run has finished (needs the C0 logs)"""
import glob, json, os, re, sys
PQ = "/bhallukah/dd25007/phaseQ"
CAP_OLD = {0: 67358, 1: 68413, 2: 66129, 3: 67358}             # C0 totals of seeds 0-3 (E1 / Phase W)
CYCLE0_CONSAM = 42282                                          # ConSam's cycle-0 draw
rhu = lambda num, den: (2 * num + den) // (2 * den)


def c0_total(seed):
    """pairs C0 asks for seed `seed`: consumed_total of the last [record] line (by epoch) over all attempt logs of PQ/runs/C0/s<seed>"""
    if seed in CAP_OLD: return CAP_OLD[seed]
    d = f"{PQ}/runs/C0/s{seed}"; assert open(f"{d}/run.done").read().strip() == "FINISHED", f"C0 seed {seed} not finished"
    by = {}
    for f in sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0])):
        for l in open(f, errors="replace"):
            if "[record] " in l:
                r = json.loads(l.split("[record] ", 1)[1]); by[r["epoch"]] = r
    return int(by[max(by)]["consumed_total"])


def arm_plan(arm, s, N=None):
    N = N if N is not None else c0_total(s)
    if arm == "M_FU":
        Q = 5000; qs = [1250] * 4
        flags = f"--merge-cycles 1,2,3,4 --merge-q-per-cycle 1250 --consam-cycle0-cut {Q} --human-pair-cap {N}"
        warm, refit = 1250, 250
    elif arm == "Q30":
        Q = rhu(30 * N, 100); qs = [Q // 4 + (1 if k < Q % 4 else 0) for k in range(4)]; assert sum(qs) == Q
        warm, refit = qs[0], rhu(Q, 20)
        flags = f"--merge-cycles 1,2,3,4 --merge-q-per-cycle 1250 --merge-q-list {','.join(map(str, qs))} --merge-warmup {warm} --merge-refit {refit} --consam-cycle0-cut {Q} --human-pair-cap {N}"
    else: raise ValueError(arm)
    assert Q <= CYCLE0_CONSAM and N - Q >= CYCLE0_CONSAM - Q
    return dict(arm=arm, seed=s, N=N, Q=Q, Q_over_N=Q / N, q_rounds=qs, merge_epochs=[10, 20, 30, 40], warmup=warm, refit=refit, cut=Q, cap=N, cycle0_consam_draw=CYCLE0_CONSAM,
                cycle0_pairs_kept=CYCLE0_CONSAM - Q, flags=flags)


if __name__ == "__main__":
    if sys.argv[1] == "flags":
        arm, s, out = sys.argv[2], int(sys.argv[3]), sys.argv[4]; p = arm_plan(arm, s); os.makedirs(out, exist_ok=True); json.dump(p, open(f"{out}/plan.json", "w"), indent=1); print(p["flags"])
    else:
        seeds = [int(x) for x in sys.argv[sys.argv.index("--seeds") + 1:]] if "--seeds" in sys.argv else [0, 1, 2, 3, 4, 5, 6, 7]
        for s in seeds:
            for a in ("M_FU", "Q30"):
                try: p = arm_plan(a, s); print(f"{a:5s} s{s} N={p['N']} Q={p['Q']} ({100 * p['Q_over_N']:.3f}%) rounds={p['q_rounds']} warm={p['warmup']} refit={p['refit']} cut={p['cut']} kept={p['cycle0_pairs_kept']}")
                except AssertionError as e: print(a, s, "n/a:", e)
