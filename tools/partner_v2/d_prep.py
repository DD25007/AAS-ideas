"""Phase V2a, part D (diverse-member matching, stage 1): sample, member schemes, image pairs to match.  CPU only; ground truth is NOT read here (labels are read by d_eval.py).
States: the K-R ep20 dumps of seeds 0-3.  For each state:
  candidates = the dump's candidate unit pairs; "answered" = unit pairs of the round-1 questions (E1 log, image pairs mapped to this state's units) and of the round's own 1,250 questions;
  rank the not-yet-answered candidates by the frozen M_FU scorer of the round (addendum 2: its final scorer models.pkl, fitted on the history + all 1,250 answers of the round);
  take 2,000 uniformly from ranks 1-2,500 and 1,000 from ranks 2,501-10,000 (numpy default_rng(0), one fresh generator per state, first range first; ties of P broken by candidate index).
Member schemes per unit (memory bank = the dump's float32 bank, cosine; the unit's medoid from the dump; duplicate-file images [KL.pool()['dup']] are never used as non-medoid members, as in LF1.a):
  M medoid only (= LF0) | N medoid + the 2 non-medoid members nearest to the medoid | U medoid + bridge + far | F medoid + 2 by farthest-point sampling inside the core.
  core = the ceil(50%) members nearest the own medoid (medoid included; all usable members if there are <= 3); roles pick from core minus the medoid.
  U: bridge = core member with the highest cosine to the OTHER unit's medoid; far = core member (not the bridge) maximising (1-cos to own medoid) + (1-cos to the other medoid).
  F: first = core member farthest from the medoid, second = core member maximising the minimum distance to {medoid, first}.   Ties: lowest pool index.
Image pairs of a scheme = all cross pairs of the two units' member sets (1 for M, at most 9 otherwise), canonical order (smaller pool index first).
usage: d_prep.py [--count-only] [--cache DIR ...]  -> /bhallukah/dd25007/phaseV2/D/{sample.npz, pairs.npy, prep.json, coverage.json}"""
import os, sys, json, argparse
import numpy as np
V = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, V); sys.path.insert(0, os.path.join(V, "tools", "partner_v"))
import vlib
from vlib import KL
from infra.lf_feature import keys_of, SHIFT
from threadpoolctl import threadpool_limits

E1 = "/bhallukah/dd25007/phaseE1"; OUT = "/bhallukah/dd25007/phaseV2/D"
SCHEMES = ("M", "N", "U", "F")


def members_of(S, dup, u, other_medoid):
    """-> dict scheme -> list of pool indices for unit u, given the medoid image of the other unit"""
    m = S.g["members"][u]; md = int(S.medoid[u]); bank = S.bank
    rest = np.array(sorted(int(x) for x in m if int(x) != md and not dup[int(x)]), dtype=np.int64)
    out = {"M": [md]}
    if len(rest) == 0:
        out["N"] = out["U"] = out["F"] = [md]; return out, 1
    sim_own = bank[rest] @ bank[md]                                   # cosine to the own medoid (bank rows are unit-norm; checked in main)
    order = np.argsort(-sim_own, kind="stable"); rest_s = rest[order]; sim_s = sim_own[order]
    usable = len(rest) + 1
    out["N"] = [md] + rest_s[:2].tolist()
    ncore = len(rest) if usable <= 3 else int(np.ceil(0.5 * usable)) - 1          # core counts the medoid; roles pick from core minus the medoid
    ncore = max(1, min(ncore, len(rest)))
    core, core_sim = rest_s[:ncore], sim_s[:ncore]
    sim_oth = bank[core] @ bank[other_medoid]
    b = int(np.lexsort((core, -sim_oth))[0]); bridge = int(core[b])
    left = [i for i in range(len(core)) if i != b]
    if left:
        score = (1 - core_sim[left]) + (1 - sim_oth[left]); f = left[int(np.lexsort((core[left], -score))[0])]; far = [int(core[f])]
    else:
        far = []
    out["U"] = [md, bridge] + far
    chosen = [md]; cand = list(range(len(core)))
    for _ in range(2):
        if not cand: break
        dmin = np.min(1 - bank[core[cand]] @ bank[chosen].T, axis=1)
        j = cand[int(np.lexsort((core[cand], -dmin))[0])]; chosen.append(int(core[j])); cand.remove(j)
    out["F"] = chosen
    return out, usable


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--count-only", action="store_true"); ap.add_argument("--cache", nargs="*", default=["/bhallukah/dd25007/phaseV/lf_cache"]); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); P = KL.pool(); dup = P["dup"]; ds_names = P["ds_names"]
    rows = []; ip_all = []; cov = {}; info = dict(states={})
    for seed in range(4):
        S = KL.KState(seed, 20, with_rerank=False)
        assert abs(float(np.linalg.norm(S.bank[:1000], axis=1).mean()) - 1.0) < 1e-4, "bank not unit-norm"
        z = S.z
        with threadpool_limits(limits=1):
            P0 = S.final_model().scores(S.X, S.sp_pair)                 # addendum 2: the round's final frozen scorer (models.pkl of the run, fitted on the history + all 1,250 answers of the round)
        pr = S.pairs; unit = S.unit
        q1 = [json.loads(l) for l in open(f"{E1}/runs/M_FU/s{seed}/logs/merge_fuse/questions_epoch10.jsonl")]
        ans = {(min(int(unit[x["img_a"]]), int(unit[x["img_b"]])), max(int(unit[x["img_a"]]), int(unit[x["img_b"]]))) for x in q1 if x["in_pool"]}
        ans |= {(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(z["q_unit_a"].tolist(), z["q_unit_b"].tolist())}     # and the pairs asked in this round
        up = np.sort(pr, axis=1); answered = np.array([(int(u), int(v)) in ans for u, v in up.tolist()])
        order = np.lexsort((np.arange(len(P0)), -np.nan_to_num(P0, nan=-1.0))); order = order[~answered[order]]           # best P first, ties by candidate index
        assert not np.isnan(P0[order[:10000]]).any(), "scorer not available for the top ranks"
        rng = np.random.default_rng(0)
        a1 = rng.choice(2500, size=2000, replace=False); a2 = 2500 + rng.choice(7500, size=1000, replace=False)
        pick = np.concatenate([order[np.sort(a1)], order[np.sort(a2)]]); rank = np.concatenate([np.sort(a1), np.sort(a2)]) + 1
        for k, ci in enumerate(pick.tolist()):
            u, v = int(pr[ci, 0]), int(pr[ci, 1]); mu, mv = int(S.medoid[u]), int(S.medoid[v])
            su, nu = members_of(S, dup, u, mv); sv, nv = members_of(S, dup, v, mu)
            ipairs = {}
            for sch in SCHEMES:
                pp = sorted({(min(x, y), max(x, y)) for x in su[sch] for y in sv[sch]}); ipairs[sch] = pp
            rows.append(dict(seed=seed, cand=ci, u=u, v=v, rank=int(rank[k]), p0=float(P0[ci]), usable_u=nu, usable_v=nv, ds=int(S.udom[u]), species=str(S.sp_pair[ci]),
                             members={sch: (su[sch], sv[sch]) for sch in SCHEMES}, pairs=ipairs))
        info["states"][seed] = dict(candidates=int(len(pr)), answered_excluded=int(answered.sum()), sampled=int(len(pick)), p_top=float(P0[pick].max()), p_min_sampled=float(P0[pick].min()))
        print(f"seed {seed}: candidates {len(pr)} answered-earlier {int(answered.sum())} sampled {len(pick)}", flush=True)
    for r in rows:
        for sch in SCHEMES: ip_all.extend(r["pairs"][sch])
    ip = np.array(sorted(set(ip_all)), dtype=np.int64).reshape(-1, 2); keys = keys_of(ip)
    from infra.lf_feature import LFCache
    have = np.zeros(len(keys), bool)
    for c in a.cache:
        lc = LFCache(c); have |= lc.lookup(keys)[1]
    cnt = {sch: int(sum(len(r["pairs"][sch]) for r in rows)) for sch in SCHEMES}
    # coverage: fraction of sampled pairs where both units have >= 3 usable images (medoid + >= 2 non-duplicate members)
    for r in rows:
        d = ds_names[r["ds"]]; c = cov.setdefault(d, dict(pairs=0, both_ge3=0, pos=None)); c["pairs"] += 1; c["both_ge3"] += int(r["usable_u"] >= 3 and r["usable_v"] >= 3)
    info.update(sampled_total=len(rows), unique_image_pairs=int(len(ip)), in_cache=int(have.sum()), to_match=int((~have).sum()), image_pairs_per_scheme=cnt, pairs_per_s=7.46,
                projected_card_hours=round(int((~have).sum()) / 7.46 / 3600, 2), caches=a.cache,
                both_ge3_overall=round(float(np.mean([r["usable_u"] >= 3 and r["usable_v"] >= 3 for r in rows])), 4))
    for d, c in cov.items(): c["frac_both_ge3"] = round(c["both_ge3"] / c["pairs"], 4)
    print(json.dumps({k: v for k, v in info.items() if k != "states"}, indent=1))
    if a.count_only: return
    # fold assignment is made in d_eval.py (needs only units); here: matcher input + the sample
    import pickle
    keys_miss = keys[~have]; rng = np.random.default_rng(0); keys_miss = keys_miss[rng.permutation(len(keys_miss))]
    np.save(f"{OUT}/pairs.npy", ip); np.save(f"{OUT}/todo.npy", np.stack([keys_miss >> SHIFT, keys_miss & ((1 << SHIFT) - 1)], 1))
    for i in range(3): np.save(f"{OUT}/todo_shard{i}.npy", np.stack([keys_miss[i::3] >> SHIFT, keys_miss[i::3] & ((1 << SHIFT) - 1)], 1))
    pickle.dump(rows, open(f"{OUT}/sample.pkl", "wb")); json.dump(info, open(f"{OUT}/prep.json", "w"), indent=1); json.dump(cov, open(f"{OUT}/coverage_prep.json", "w"), indent=1)


if __name__ == "__main__":
    main()
