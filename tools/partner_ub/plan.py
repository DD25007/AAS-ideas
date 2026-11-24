"""Phase UB: budget arithmetic of the NOD-Q30 arm of a base (addendum 2: DINOv2-free; the budget is the same as Q30's) (same arithmetic as tools/partner_r/plan.py, Phase W / R):
  N_s^B = consumed_total of the last cycle record of THAT base's own `aas` run at the same seed (same recipe);  Q = round_half_up(0.30 N_s^B) cut from the cycle-0 pairs, total capped at N_s^B;
  rounds at cycles 1-4: Q//4 questions (+1 for the first Q%4 rounds), warm-up = the first round, refit = round_half_up(Q/20); cycle-0 draw read from the same aas run's cycle-0 record.
usage: plan.py q30 <base> <recipe> <seed>   -> prints the hook flags"""
import glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import jobs as J
rhu = lambda num, den: (2 * num + den) // (2 * den)


def aas_records(base, recipe, seed, part="part2", d=None):
    """[record] lines of the base's aas run (hook log), last wins per epoch"""
    d = d or J.run_dir(part, base, recipe, "aas", seed); by = {}
    for f in sorted(glob.glob(f"{d}/**/attempt_*.log", recursive=True)) + sorted(glob.glob(f"{d}/attempt_*.log")):
        for l in open(f, errors="replace"):
            if "[record] " in l:
                r = json.loads(l.split("[record] ", 1)[1]); by[r["epoch"]] = r
    return by


def q30_numbers(base, recipe, seed, part="part2", d=None):
    d = d or J.run_dir(part, base, recipe, "aas", seed); assert os.path.exists(f"{d}/run.done") and open(f"{d}/run.done").read().strip().startswith("FINISHED"), f"{base} aas seed {seed} not finished"
    by = aas_records(base, recipe, seed, part, d); N = int(by[max(by)]["consumed_total"]); c0 = int(by[min(by)]["consumed_total"]); Q = rhu(30 * N, 100)
    qs = [Q // 4 + (1 if k < Q % 4 else 0) for k in range(4)]; assert sum(qs) == Q and Q <= c0 and N - Q >= c0 - Q
    return dict(N=N, Q=Q, q_rounds=qs, warmup=qs[0], refit=rhu(Q, 20), cycle0_draw=c0)


def nod_flags(base, recipe, seed, outdir, d=None, smoke=False):
    """smoke: a 2-epoch run with the AL cycles at epochs 0 and 1 has ONE merge round (cycle 1 = epoch 1), asking the first round's count; the cut and the cap are the base's own numbers"""
    p = q30_numbers(base, recipe, seed, "part2", d); json.dump(p, open(f"{outdir}/plan.json", "w"), indent=1)
    cyc, ql = ("1", str(p["q_rounds"][0])) if smoke else ("1,2,3,4", ",".join(map(str, p["q_rounds"])))
    return (f"--merge-queries fuse_u --merge-no-dino --merge-state-dir {outdir}/merge_state --merge-cycles {cyc} --merge-q-per-cycle 1250 --merge-q-list {ql} "
            f"--merge-warmup {p['warmup']} --merge-refit {p['refit']} --consam-cycle0-cut {p['Q']} --human-pair-cap {p['N']}")


if __name__ == "__main__":
    if sys.argv[1] == "q30": print(json.dumps(q30_numbers(*sys.argv[2:4], int(sys.argv[4])), indent=1))
