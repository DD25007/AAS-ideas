"""Phase R: budget arithmetic and flags of the 7 arms (+ the full-supervision gate run) for any train-seed (reports/phaseR_prereg.md "Arms"; same arithmetic as tools/partner_q/plan.py).
N_s  = the pairs C0 asks for seed s in the 256x128 recipe = consumed_total of the last cycle record of C0's own run (E1 / Phase Q: 67,358 / 68,413 / 66,129 / 67,358 for seeds 0-3).
N_s^sq = the same for C0-SQ (the C0 command line with --train-input sq224), read from this phase's own C0SQ run logs.
  C0CUT  : C0 + --consam-cycle0-cut Q --human-pair-cap N_s, Q = round_half_up(0.30 N_s); no --merge-queries (no questions).
  Q30SQ  : Q30's flags (Q = rhu(0.30 N_s^sq); rounds Q//4 (+1 for the first Q%4); warm-up = first round; refit rhu(Q/20); cut = Q; cap = N_s^sq) + --train-input sq224.
  Q45    : as Q30 with Q = rhu(0.45 N_s), Q capped at (cycle-0 pairs of C0 - 2,000) if larger (never binds for seeds 0-3: Q <= 30,786 < 40,282).
  FRONT30: as Q30 (Q = rhu(0.30 N_s)) with --merge-round-shares 0.40,0.40,0.15,0.05 (largest-remainder split of Q, ties to the earlier round); warm-up = first round (8,083 for Q = 20,207); refit rhu(Q/20).
  SKY256 / SKYSQ: --full-supervision (no -s), pool only; SKYSQ adds --train-input sq224.     GSUP = SKY256 at train-seed 0 (the gate G-sup run).
usage: plan.py flags <ARM> <seed> <outdir>      prints the flag string (without --merge-queries / --merge-state-dir / --logs-dir, which run_job.sh adds) and writes <outdir>/plan.json
       plan.py table                            prints the plan of every arm whose inputs exist"""
import glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
PR = "/bhallukah/dd25007/phaseR"
CAP256 = {0: 67358, 1: 68413, 2: 66129, 3: 67358}              # C0 totals of seeds 0-3 (E1 / Phase W / Phase Q)
CYCLE0_256 = 42282                                             # ConSam's cycle-0 draw (256x128, every seed; checked from the C0 logs of seeds 4-7 in Phase Q)
rhu = lambda num, den: (2 * num + den) // (2 * den)
FRONT_SHARES = "0.40,0.40,0.15,0.05"
ARMS = ("C0CUT", "SKY256", "SKYSQ", "C0SQ", "Q30SQ", "Q45", "FRONT30", "GSUP")
SEEDS = {"C0CUT": (0, 1, 2, 3), "SKY256": (1, 2, 3), "SKYSQ": (0, 1, 2, 3), "C0SQ": (0, 1, 2, 3), "Q30SQ": (0, 1, 2, 3), "Q45": (0, 1, 2, 3), "FRONT30": (0, 1, 2, 3), "GSUP": (0,)}


def records(rundir):
    """[record] lines (by epoch, last attempt wins) of all attempt logs of a run directory"""
    by = {}
    for f in sorted(glob.glob(f"{rundir}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0])):
        for l in open(f, errors="replace"):
            if "[record] " in l:
                r = json.loads(l.split("[record] ", 1)[1]); by[r["epoch"]] = r
    return by


def c0sq(seed):
    d = f"{PR}/runs/C0SQ/s{seed}"; assert os.path.exists(f"{d}/run.done") and open(f"{d}/run.done").read().strip() == "FINISHED", f"C0SQ seed {seed} not finished"
    by = records(d); return int(by[max(by)]["consumed_total"]), int(by[0]["consumed_total"])      # N_s^sq, cycle-0 draw


def split(Q, shares=(1, 1, 1, 1)):
    from fractions import Fraction
    from infra.merge_oracle import split_by_shares
    s = [Fraction(x) for x in (shares.split(",") if isinstance(shares, str) else map(str, shares))]
    t = sum(s); return split_by_shares(Q, [x / t for x in s]) if t != 1 else split_by_shares(Q, s)


def arm_plan(arm, s):
    base = dict(arm=arm, seed=s)
    if arm in ("SKY256", "GSUP", "SKYSQ"):
        sq = arm == "SKYSQ"
        return dict(base, flags="--full-supervision" + (" --train-input sq224" if sq else ""), supervised=True, sq224=sq)
    sq = arm in ("C0SQ", "Q30SQ")           # ("Q30" = Phase W's Q30 at 256x128: used by the gates G-off / G-share only)
    if arm == "C0SQ":
        return dict(base, flags="--train-input sq224", supervised=False, sq224=True)
    N, c0 = (c0sq(s) if arm == "Q30SQ" else (CAP256[s], CYCLE0_256))
    frac = {"C0CUT": 30, "Q30SQ": 30, "FRONT30": 30, "Q45": 45, "Q30": 30}[arm]
    Q = rhu(frac * N, 100); cap_note = None
    if arm == "Q45" and Q > c0 - 2000: cap_note = f"Q capped from {Q} to {c0 - 2000}"; Q = c0 - 2000
    tail = " --train-input sq224" if sq else ""
    if arm == "C0CUT":
        flags = f"--consam-cycle0-cut {Q} --human-pair-cap {N}"
        return dict(base, N=N, Q=Q, Q_over_N=Q / N, q_rounds=[], cut=Q, cap=N, cycle0_consam_draw=c0, cycle0_pairs_kept=c0 - Q, flags=flags, merge=False, sq224=False, supervised=False)
    shares = FRONT_SHARES if arm == "FRONT30" else "0.25,0.25,0.25,0.25"
    qs = split(Q, shares); assert sum(qs) == Q
    if arm != "FRONT30": assert qs == [Q // 4 + (1 if k < Q % 4 else 0) for k in range(4)]
    warm, refit = qs[0], rhu(Q, 20)
    if arm == "FRONT30": qpart = f"--merge-q-per-cycle 1250 --merge-round-shares {FRONT_SHARES}"
    else: qpart = f"--merge-q-per-cycle 1250 --merge-q-list {','.join(map(str, qs))}"
    flags = f"--merge-cycles 1,2,3,4 {qpart} --merge-warmup {warm} --merge-refit {refit} --consam-cycle0-cut {Q} --human-pair-cap {N}{tail}"
    assert Q <= c0 and N - Q >= c0 - Q
    return dict(base, N=N, Q=Q, Q_over_N=Q / N, q_rounds=qs, merge_epochs=[10, 20, 30, 40], warmup=warm, refit=refit, cut=Q, cap=N, cycle0_consam_draw=c0, cycle0_pairs_kept=c0 - Q,
                flags=flags, merge=True, sq224=sq, supervised=False, cap_note=cap_note, shares=shares)


if __name__ == "__main__":
    if sys.argv[1] == "flags":
        arm, s, out = sys.argv[2], int(sys.argv[3]), sys.argv[4]; p = arm_plan(arm, s); os.makedirs(out, exist_ok=True); json.dump(p, open(f"{out}/plan.json", "w"), indent=1); print(p["flags"])
    else:
        for a in ARMS:
            for s in SEEDS[a]:
                try:
                    p = arm_plan(a, s); print(f"{a:8s} s{s} " + (f"N={p['N']} Q={p['Q']} ({100 * p['Q_over_N']:.3f}%) rounds={p['q_rounds']} warm={p.get('warmup')} refit={p.get('refit')} cut={p['cut']} kept={p['cycle0_pairs_kept']} {p.get('cap_note') or ''}" if "N" in p else "flags: " + p["flags"]))
                except (AssertionError, KeyError, FileNotFoundError) as e: print(a, s, "n/a:", e)
