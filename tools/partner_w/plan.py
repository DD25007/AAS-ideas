"""Phase W: the budget arithmetic of the three arms (pre-registered; reports/phaseW_prereg.md section 2).  usage: plan.py [--write]  -> /bhallukah/dd25007/phaseW/plan.json
N_s = the C0 pair total of seed s (= the human-pair cap).  Integer arithmetic only (round_half_up(x) = floor(x + 1/2)).
  Q15: Q = round_half_up(0.15 N_s)    Q30: Q = round_half_up(0.30 N_s)    E: Q = 5,000 (M_FU's Q = round(0.0743 * mean N) = 5,001.5 -> 5,000 as in E1; same cut, same cap)
  rounds: 4, with counts Q//4 (+1 for the first Q%4 rounds); warm-up = round_half_up(0.25 Q); refit every round_half_up(0.05 Q); cycle-0 cut = Q; cap = N_s."""
import json, sys
CAP = {0: 67358, 1: 68413, 2: 66129, 3: 67358}            # C0 totals of seeds 0-3 (phaseD2 evaluate.C0_TOTAL)
CYCLE0_CONSAM = 42282                                     # ConSam's cycle-0 draw (E1 logs: ml_left + cl_left + cut = 12,078 + 25,204 + 5,000, identical on all seeds)
M_FU_EPOCHS = [10, 20, 30, 40]; E_EPOCHS = [0, 5, 10, 15]                    # StepLR(step_size=20): first LR drop at epoch 20 -> {0, 5, 10, 15}
rhu = lambda num, den: (2 * num + den) // (2 * den)       # round_half_up(num/den) for positive integers


def arm_plan(arm, s):
    N = CAP[s]
    Q = {"Q15": rhu(15 * N, 100), "Q30": rhu(30 * N, 100), "E": 5000}[arm]
    qs = [Q // 4 + (1 if k < Q % 4 else 0) for k in range(4)]
    assert sum(qs) == Q
    warm, refit = rhu(Q, 4), rhu(Q, 20)
    assert warm == qs[0], (arm, s, warm, qs)             # round 1 is exactly the warm-up in every case (checked: no Q has Q mod 4 == 1)
    epochs = E_EPOCHS if arm == "E" else M_FU_EPOCHS
    flags = f"--merge-cycles 1,2,3,4 --merge-q-per-cycle 1250 --consam-cycle0-cut {Q} --human-pair-cap {N}"
    if arm in ("Q15", "Q30"):
        flags = f"--merge-cycles 1,2,3,4 --merge-q-per-cycle 1250 --merge-q-list {','.join(map(str, qs))} --merge-warmup {warm} --merge-refit {refit} --consam-cycle0-cut {Q} --human-pair-cap {N}"
    if arm == "E":
        flags = f"--merge-cycles 1,2,3,4 --merge-q-per-cycle 1250 --merge-epochs {','.join(map(str, epochs))} --consam-cycle0-cut {Q} --human-pair-cap {N}"
    assert Q <= CYCLE0_CONSAM
    return dict(arm=arm, seed=s, N=N, Q=Q, Q_over_N=Q / N, q_rounds=qs, merge_epochs=epochs, warmup=warm, refit=refit, cut=Q, cap=N, cycle0_consam_draw=CYCLE0_CONSAM,
                cycle0_pairs_kept=CYCLE0_CONSAM - Q, cap_binds_at_cycle0=bool(N - Q < CYCLE0_CONSAM), flags=flags)


def main():
    P = {f"{a}_s{s}": arm_plan(a, s) for a in ("E", "Q15", "Q30") for s in range(4)}
    for k, v in P.items():
        print(f"{k:8s} N={v['N']} Q={v['Q']} ({100 * v['Q_over_N']:.3f}% of N) rounds={v['q_rounds']} warm-up={v['warmup']} refit={v['refit']} cut={v['cut']} cycle-0 pairs kept={v['cycle0_pairs_kept']} epochs={v['merge_epochs']} cap binds at cycle 0: {v['cap_binds_at_cycle0']}")
    if "--write" in sys.argv:
        json.dump(P, open("/bhallukah/dd25007/phaseW/plan.json", "w"), indent=1); print("-> /bhallukah/dd25007/phaseW/plan.json")


if __name__ == "__main__":
    main()
