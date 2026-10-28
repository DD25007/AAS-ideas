"""AAS U_os check, C0 seed 0, one AL cycle.  CPU only, read-only on the run directory.
usage: c0_cycle.py <epoch in 10 20 30 40>   ->  /bhallukah/dd25007/aas_uos/c0_e<epoch>.json (+ rerank/pool arrays)

State used (no state saved at the START of the epoch exists): resume_epoch<e>.pth of the C0 s0 run = memory bank at the END of epoch e (the select ran on the memory bank at the
START of epoch e), plus the sampler's cumulative ML/CL lists; the constraints in force at the start of epoch e are the prefix of those lists whose length is read from the run's [record]
line of the previous cycle (checked against the logged ml/cl sha256).  The rerank matrix is recomputed on the CPU (tools/partner_e2/rerank_cpu.jaccard_cpu).
The sampler is the REAL ConsistencySampling.select, text-patched only to stash its locals at the return (same patch as tools/fragment_sim/common.make_probe)."""
import os, sys, json, time, inspect, textwrap, argparse, collections, io, contextlib, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "tools", "partner_d1")); sys.path.insert(0, os.path.join(REPO, "tools", "partner_e2"))
import numpy as np, torch
import torch.nn.functional as F
import spcl.utils.constrained_clustering as _cc
import spcl.sampling.consistency as cons
from spcl.sampling.consistency import ConsistencySampling
from spcl.utils.run_record import _pairs_sha
import common as D1C          # tools/partner_d1/common (final_labels, pool_meta)
import frag as D1F            # tools/partner_d1/frag (units_of, fragment_rows)
import rerank_cpu as RC       # tools/partner_e2/rerank_cpu (jaccard_cpu)

RUN = "/bhallukah/dd25007/archive/idea-1/runs/C0_consam_det/logs"
OUT = "/bhallukah/dd25007/aas_uos"
# cumulative (ML, CL) after each cycle, from the run's [record] lines (P2b_full_gate, bit-identical to C0 s0); key = epoch of the cycle
CUM = {0: (13593, 28689), 10: (16709, 36294), 20: (19756, 40941), 30: (21465, 43454), 40: (22524, 44834)}
SHA = {  # logged ml_sha256 / cl_sha256 after the cycle
    0: ("1d026a5921556cd7fbc6108bd48d0699714fb5b54dec5eeab1919d6616a64f4b", "99ef8fc1341a81f61bff4838fb7c45fa46bcaf498746780dd4ebd6ac90435a1e"),
    10: ("4a688947a4f57a45da4c5fa92fb7120549229f9515f94f1ced639b641b96af4e", "73e7e68fd938d1a320cec90cec1e74d10162985e152eeb1ba9a1507cce24b260"),
    20: ("e80b964fc3ddae5f4aae6c22b5ef036acbed04fbdd354759353ba6e4c0b58c44", "02e0ebc50bca908e3f29929aa1af41fd4ba03fca5463de326e8a880349d53501"),
    30: ("58fe8c760e87c48b3a9ece0fa73f494fd046ced65842380b935d2a807818caba", "1f24e4c2661c2989a85ea6b88eeace9d29633bbfbf7bcd123186f14abab06341"),
    40: ("9a520d5b9998db0cfc2fe2504606fae8b90fff8f8d583c98dec1c110f45c34ad", "fa64b39e3e64eb502e18ba7d73db6bcbe8243bf369aada958e3b644e6bf9faa1")}
# logged by the run at this cycle (P2b_full_gate/attempt_*.log): [record] n_regions, images_covered, n_dbscan_raw, n_dbscan_aas, n_finch; 'pairs pos, neg' (U_us), 'cross_pairs pos, neg' (U_os); repeats = 'continue...' lines
LOGGED = {10: dict(n_regions=1021, images_covered=18981, n_dbscan_raw=867, n_dbscan_aas=4537, n_finch=2804, us=(3322, 12385), os=(245, 405), repeats=530, shortfall=31568),
          20: dict(n_regions=1386, images_covered=16669, n_dbscan_raw=1154, n_dbscan_aas=5370, n_finch=2976, us=(3633, 5059), os=(393, 585), repeats=1096, shortfall=34595),
          30: dict(n_regions=1074, images_covered=15197, n_dbscan_raw=1194, n_dbscan_aas=4016, n_finch=2745, us=(2290, 2587), os=(256, 365), repeats=929, shortfall=38067),
          40: dict(n_regions=969, images_covered=12733, n_dbscan_raw=1236, n_dbscan_aas=3498, n_finch=2607, us=(1591, 1521), os=(220, 292), repeats=831, shortfall=39850)}
BUDGET = 42289


def deliverable_merges(pairs, unit, gt):
    """merges a set of answered-same pairs delivers: per GT identity g, the graph on units whose edges are the pairs (a, b) with gt[a] == gt[b] == g in two different units;
    delivered = sum_g (units touched - connected components) = the part of sum_g (units holding g - 1) these pairs can close.  (A pair whose two images are GT-same always links two units holding g.)"""
    par = {}
    def find(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    delivered = 0
    for a, b in pairs:
        if a == b or gt[a] != gt[b] or unit[a] == unit[b]: continue
        ra, rb = find((int(gt[a]), int(unit[a]))), find((int(gt[a]), int(unit[b])))
        if ra != rb: par[ra] = rb; delivered += 1
    return delivered


def log(*a): print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)
T0 = time.time()


def make_probe(args_ns, G, ml, cl, n):
    _cc.CANONICAL_PAIRS = True; _cc.NP3_PER_CLUSTER_SKIP = False
    src = textwrap.dedent(inspect.getsource(ConsistencySampling.select))
    old = "        return self.ml_pairs, self.cl_pairs\n    except KeyboardInterrupt:"
    assert src.count(old) == 1
    keep = ("labels_dbscan", "clusters_dbscan", "labels_finch", "clusters_finch", "cluster_label_maps", "inconsistent_dbscan_labels", "inconsistent_finch_labels",
            "sampling_pool", "medoids", "inter_cluster_sampling_pool", "cross_pairs", "pairs", "all_pairs", "all_probs", "p_y", "p_cross", "idx_same", "random_selected_pairs", "cluster_iou")
    src = src.replace(old, f"        self._dbg = {{k: v for k, v in locals().items() if k in {keep!r}}}\n" + old, 1)
    ns = dict(vars(cons)); exec(src, ns)
    class Probe(ConsistencySampling): pass
    Probe.select = ns["select"]
    S = Probe(thresh=0.6, min_samples=4, metric="precomputed", num_gt_ids_gallery=0, args=args_ns)
    S.set_gt_labels([int(x) for x in G]); S.set_constraints(list(ml), list(cl)); S.n = n
    return S


def main(e, fe=None):
    fe = e if fe is None else fe                    # epoch whose resume file supplies the memory bank (default: the same file as the constraints)
    tag_f = "" if fe == e else f"_f{fe}"
    torch.set_num_threads(8)    # rerank_cpu sets 1 at import; the rerank loops are numpy, the label_sim tensors below profit from more
    meta = D1C.pool_meta(); G, dset = meta["G"], meta["dset"]; N = len(G)
    st = torch.load(f"{RUN}/resume_epoch{e}.pth", map_location="cpu", weights_only=False)
    assert st["epoch"] == e and st["format"] in ("aas-ideas/resume/v1", "beca-al/resume/v1")
    A = st["args"]
    if fe != e:
        sf = torch.load(f"{RUN}/resume_epoch{fe}.pth", map_location="cpu", weights_only=False); assert sf["epoch"] == fe
        feat = sf["memory_features"].float(); del sf
    else: feat = st["memory_features"].float()
    ml_all = [tuple(map(int, p)) for p in st["sampler_ml"]]; cl_all = [tuple(map(int, p)) for p in st["sampler_cl"]]
    assert (len(ml_all), len(cl_all)) == CUM[e]
    assert (_pairs_sha(ml_all), _pairs_sha(cl_all)) == SHA[e], "resume lists do not match the logged sha"
    pre = CUM[e - 10]
    ml0, cl0 = ml_all[:pre[0]], cl_all[:pre[1]]
    assert (_pairs_sha(ml0), _pairs_sha(cl0)) == SHA[e - 10], "prefix does not match the logged sha of the previous cycle"
    ask_ml, ask_cl = ml_all[pre[0]:], cl_all[pre[1]:]
    log(f"epoch {e}: pre-cycle constraints {len(ml0)} ML / {len(cl0)} CL (sha ok); actual asked this cycle {len(ask_ml)} ML / {len(ask_cl)} CL")
    gt = np.asarray(G)
    # consistency of my GT with the run's answers
    assert all(gt[a] == gt[b] for a, b in ask_ml) and all(gt[a] != gt[b] for a, b in ask_cl), "GT of pool_meta does not reproduce the run's answers"

    rpath = f"{OUT}/rerank_e{fe}.npy"
    if os.path.exists(rpath): rerank = np.load(rpath)
    else:
        rerank = RC.jaccard_cpu(F.normalize(feat, dim=1)); np.save(rpath + ".tmp.npy", rerank); os.replace(rpath + ".tmp.npy", rpath)
    log("rerank", rerank.shape, rerank.dtype)

    args_ns = argparse.Namespace(dataset="wildlife", consam_sim_thresh=A["consam_sim_thresh"], consam_k=5, consam_eps=A["consam_eps"])
    S = make_probe(args_ns, gt, ml0, cl0, BUDGET)
    np.random.seed(12345)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        S.select(features=feat.clone(), rerank_dist=rerank)
    printed = buf.getvalue()
    log("select done;", [l for l in printed.splitlines() if l.startswith(("eps", "pairs pos", "cross_pairs", "Budget"))])
    D = S._dbg
    out = dict(epoch=e, feature_epoch=fe, printed=[l for l in printed.splitlines() if l.startswith(("eps", "pairs pos", "cross_pairs", "Budget"))],
               n_continue_repeats=printed.count("continue..."), logged=LOGGED[e])
    out["recomputed"] = dict(n_regions=S.rec_n_regions, images_covered=S.rec_cov, n_dbscan_raw=S.rec_n_dbscan_raw, n_dbscan_aas=S.rec_n_dbscan_aas, n_finch=S.rec_n_finch, shortfall=S.rec_shortfall)

    # ---- regions, left-out clusters ------------------------------------------------------------------------------------------------------------
    lab_db, lab_fi = np.asarray(D["labels_dbscan"]), np.asarray(D["labels_finch"])
    clm = D["cluster_label_maps"]
    reg_db = set(l for ls in D["inconsistent_dbscan_labels"] for l in ls); reg_fi = set(l for ls in D["inconsistent_finch_labels"] for l in ls)
    def split(lmap, inreg):
        r = dict(total=len(lmap), in_region=0, left_out=0, left_out_singletons=0, left_out_size_ge2=0, in_region_singletons=0, in_region_size_ge2=0, images_left_out=0, singletons_total=0)
        for c, mem in lmap.items():
            sz = len(mem)
            if sz == 1: r["singletons_total"] += 1
            if c in inreg:
                r["in_region"] += 1; r["in_region_singletons" if sz == 1 else "in_region_size_ge2"] += 1
            else:
                r["left_out"] += 1; r["images_left_out"] += sz; r["left_out_singletons" if sz == 1 else "left_out_size_ge2"] += 1
        return r
    out["dbscan_clusters"] = split(clm["dbscan"], reg_db); out["finch_clusters"] = split(clm["finch"], reg_fi)
    region_imgs = set().union(*D["sampling_pool"]["S_k"]); reg_mask = np.zeros(N, bool); reg_mask[list(region_imgs)] = True
    # FINCH side images in regions (should equal the DBSCAN side)
    fi_mask = np.zeros(N, bool)
    for c in reg_fi: fi_mask[list(clm["finch"][c])] = True
    out["images_in_regions"] = int(reg_mask.sum()); out["images_in_regions_finch_side"] = int(fi_mask.sum()); out["images_in_regions_same_set"] = bool((fi_mask == reg_mask).all())
    out["images_total"] = N
    rsz = np.array([len(s) for s in D["sampling_pool"]["S_k"]]); out["region_size"] = dict(min=int(rsz.min()), median=float(np.median(rsz)), max=int(rsz.max()), n_regions=len(rsz))
    out["n_dbscan_clusters_per_region"] = dict(mean=float(np.mean([len(x) for x in D["inconsistent_dbscan_labels"]])), max=int(max(len(x) for x in D["inconsistent_dbscan_labels"])))
    med = D["medoids"]; med_arr = np.array([med[k] for k in range(len(med))])
    out["medoids"] = dict(n=len(med_arr), unique=int(len(set(med_arr.tolist()))),
                          medoid_in_dbscan_singleton=int(sum(1 for m in med_arr if len(clm["dbscan"][lab_db[m]]) == 1)),
                          medoid_in_finch_singleton=int(sum(1 for m in med_arr if len(clm["finch"][lab_fi[m]]) == 1)))
    out["images_with_a_medoid_cluster"] = None

    # ---- U_os construction ---------------------------------------------------------------------------------------------------------------------
    n = len(med_arr); sim_thresh = A["consam_sim_thresh"]
    Dm = rerank[np.ix_(med_arr, med_arr)]
    cnt = collections.Counter(); intended = []; actual = []
    for i in range(n):
        d = [Dm[i, j] for j in range(n) if j != i]
        top = np.argsort(d)[:5]                                    # positions in the list WITHOUT i
        for p in top:
            true_j = int(p) if p < i else int(p) + 1               # the neighbour the position stands for
            intended.append((i, true_j, 1 - float(Dm[i, true_j])))
            code_j = int(p)                                        # what consistency.py:322 looks up: medoids[closest_k[j]] with the unshifted index
            kind = "self" if code_j == i else ("correct" if code_j < i else "shifted")
            sim = 1 - float(Dm[i, code_j]); cnt[kind] += 1; cnt[kind + "_pass"] += int(sim >= sim_thresh)
            actual.append((i, code_j, sim, kind, sim >= sim_thresh))
    cp = np.asarray(D["cross_pairs"]); out["U_os"] = dict(
        n_regions=n, candidates_before_threshold=len(actual), kept_after_threshold=len(cp), by_kind=dict(cnt),
        intended_pairs_total=len(intended), intended_pass_threshold=int(sum(1 for _, _, s in intended if s >= sim_thresh)),
        last_region_ever_partner=bool(any(j == n - 1 for _, j, *_ in actual)), regions_with_5_pairs_kept=None,
        unique_unordered_nonself=len({(min(int(a), int(b)), max(int(a), int(b))) for a, b in cp if a != b}), self_pairs=int(sum(1 for a, b in cp if a == b)),
        gt_same=int(sum(1 for a, b in cp if gt[a] == gt[b])), gt_same_nonself=int(sum(1 for a, b in cp if a != b and gt[a] == gt[b])),
        cross_dataset=int(sum(1 for a, b in cp if dset[a] != dset[b])))
    # sanity: my re-derivation of the kept pairs equals the sampler's list
    mine = [(int(med_arr[i]), int(med_arr[j])) for i, j, s, k, ok in actual if ok]
    out["U_os"]["rederivation_equals_sampler_list"] = bool(mine == [tuple(map(int, x)) for x in cp])
    sims_os = 1 - rerank[cp[:, 0], cp[:, 1]]; out["U_os"]["sim_min_kept"] = float(sims_os.min()); out["U_os"]["sim_median_kept"] = float(np.median(sims_os))

    # ---- U_us and the sampling step -------------------------------------------------------------------------------------------------------------
    pr = np.asarray(D["pairs"]); allp = np.asarray(D["all_pairs"]); allpr = np.asarray(D["all_probs"]); nus = len(pr)
    p_us = allpr[:nus]; p_os = allpr[nus:]
    sim_us = 1 - rerank[pr[:, 0], pr[:, 1]]
    out["U_us"] = dict(size=int(nus), gt_same=int(sum(1 for a, b in pr if gt[a] == gt[b])), p_positive=int((p_us > 0).sum()), p_positive_with_sim_below_smin=int(((p_us > 0) & (sim_us < sim_thresh)).sum()),
                       sim_below_smin_total=int((sim_us < sim_thresh).sum()), self_pairs=int((pr[:, 0] == pr[:, 1]).sum()))
    out["U_os"]["p_positive"] = int((p_os > 0).sum())
    out["sampling"] = dict(budget=BUDGET, nonzero_probs=int((allpr > 0).sum()), len_all_pairs=len(allp), n_drawn=len(D["idx_same"]), budget_binding=bool((allpr > 0).sum() > BUDGET),
                           eps_mass_cross=float(sum(allpr[nus:])))
    # the semantics of consistency.py:267/272 (chained boolean indexing assigns into a copy)
    t = np.array([0.1, 0.5, 0.2, 0.9]); m = np.array([True, True, True, False]); t[m][t[m] < 0.3] = 0.0
    out["chained_index_assignment_changes_array"] = bool((t != np.array([0.1, 0.5, 0.2, 0.9])).any())

    # ---- asked pairs: reproduced draw and the run's actual pairs --------------------------------------------------------------------------------
    key = lambda a, b: frozenset((int(a), int(b)))
    set_us = {key(a, b) for a, b in pr}; set_os = {key(a, b) for a, b in cp}
    prev = {key(a, b) for a, b in ml0 + cl0}
    def classify(pairs):
        c = collections.Counter(); same = collections.Counter()
        for a, b in pairs:
            k = key(a, b); o = "os_only" if (k in set_os and k not in set_us) else "us_only" if (k in set_us and k not in set_os) else "both" if (k in set_os and k in set_us) else "neither"
            if len(k) == 1: o_self = True
            c[o] += 1; same[o] += int(gt[a] == gt[b])
        return {o: dict(n=c[o], same=same[o]) for o in c}
    actual_pairs = ask_ml + ask_cl
    out["actual_asked"] = dict(n=len(actual_pairs), ml=len(ask_ml), cl=len(ask_cl), self_pairs=int(sum(1 for a, b in actual_pairs if a == b)),
                               by_pool=classify(actual_pairs), self_pairs_in_U_os=int(sum(1 for a, b in actual_pairs if a == b and key(a, b) in set_os)),
                               distinct=len({key(a, b) for a, b in actual_pairs}))
    repro = S.ml_pairs[len(ml0):] + S.cl_pairs[len(cl0):]
    out["reproduced_asked"] = dict(n=len(repro), ml=len(S.ml_pairs) - len(ml0), cl=len(S.cl_pairs) - len(cl0), by_pool=classify(repro))
    sa, sr = {key(a, b) for a, b in actual_pairs}, {key(a, b) for a, b in repro}
    out["asked_overlap"] = dict(actual=len(sa), reproduced=len(sr), both=len(sa & sr), actual_only=len(sa - sr), reproduced_only=len(sr - sa))
    # origin by first draw index (the reproduced draw order)
    org = collections.Counter(); org_same = collections.Counter(); seen = set(prev)
    for idx in D["idx_same"]:
        a, b = allp[idx]; k = key(a, b)
        if k in seen: continue
        seen.add(k); o = "U_us" if idx < nus else "U_os"; org[o] += 1; org_same[o] += int(gt[a] == gt[b])
    out["reproduced_asked_by_first_draw_origin"] = {o: dict(n=org[o], same=org_same[o]) for o in org}
    out["pool_overlap_us_os"] = len(set_us & set_os); out["pool_prev_asked_in_us"] = len(set_us & prev); out["pool_prev_asked_in_os"] = len(set_os & prev)

    # ---- states for the coverage measure --------------------------------------------------------------------------------------------------------
    fn = F.normalize(feat, dim=1)
    def state(ml, cl, tag):
        P = D1C.final_labels(fn, ml, cl, indep_thres=st["indep_thres"], rerank_dist=rerank)
        np.save(f"{OUT}/P_{tag}_e{e}{tag_f}.npy", P); return P
    states = {"before": state(ml0, cl0, "before"), "after": state(ml_all, cl_all, "after")}
    log("states done; units", {k: int(len(np.unique(v))) for k, v in states.items()})
    out["units"] = {k: int(len(np.unique(v))) for k, v in states.items()}
    ds_names = sorted(set(dset.tolist()))
    pools = {"U_os": cp, "U_us": pr, "U_os+U_us": np.vstack([cp, pr])}
    out["coverage"] = {}
    for tag, P in states.items():
        u = D1F.units_of(P, fn.numpy(), dset); rows = D1F.fragment_rows(u, gt, dset, ds_names); unit = u["unit"]
        reg_unit = np.zeros(u["U"], bool); reg_unit[np.unique(unit[reg_mask])] = True            # unit has >= 1 image in a region
        med_unit = np.zeros(u["U"], bool); med_unit[np.unique(unit[med_arr])] = True            # unit holds >= 1 region medoid
        pairset = {}
        for name, pp in pools.items():
            s = set()
            for a, b in pp:
                s.add((int(unit[a]), int(unit[b]))); s.add((int(unit[b]), int(unit[a])))
            pairset[name] = s
        cov = {"needed_merges": len(rows)}
        for name in pools: cov["covered_by_" + name] = int(sum(1 for r in rows if any((r["unit"], p) in pairset[name] for p in r["partners"])))
        # strict reading: the fragment's unit pair with its LARGEST-unit partner is not distinguished here; 'partners' = every other unit of the dataset holding the identity (D1)
        cov["fragment_unit_outside_all_regions"] = int(sum(1 for r in rows if not reg_unit[r["unit"]]))
        cov["all_partner_units_outside_all_regions"] = int(sum(1 for r in rows if r["partners"] and not any(reg_unit[p] for p in r["partners"])))
        cov["fragment_or_all_partners_outside"] = int(sum(1 for r in rows if (not reg_unit[r["unit"]]) or (r["partners"] and not any(reg_unit[p] for p in r["partners"]))))
        cov["fragment_has_no_medoid"] = int(sum(1 for r in rows if not med_unit[r["unit"]]))
        cov["no_partner_has_a_medoid"] = int(sum(1 for r in rows if r["partners"] and not any(med_unit[p] for p in r["partners"])))
        cov["cannot_be_in_U_os_by_construction"] = int(sum(1 for r in rows if (not med_unit[r["unit"]]) or (r["partners"] and not any(med_unit[p] for p in r["partners"]))))
        cov["fragment_partner_pairs"] = int(sum(len(r["partners"]) for r in rows))
        for name in pools:
            cov["fragment_partner_pairs_covered_by_" + name] = int(sum(1 for r in rows for p in r["partners"] if (r["unit"], p) in pairset[name]))
            cov["merges_deliverable_by_" + name] = deliverable_merges([tuple(x) for x in pools[name]], unit, gt)
        cov["fragments_with_no_partner_in_dataset"] = int(sum(1 for r in rows if not r["partners"]))
        cov["units_total"] = int(u["U"]); cov["units_outside_all_regions"] = int((~reg_unit).sum()); cov["units_holding_a_medoid"] = int(med_unit.sum())
        # U_os pairs that are useful in the strict sense: GT-same, different units
        cov["U_os_pairs_gt_same_cross_unit"] = int(sum(1 for a, b in cp if a != b and gt[a] == gt[b] and unit[a] != unit[b]))
        cov["U_os_pairs_gt_same_same_unit"] = int(sum(1 for a, b in cp if a != b and gt[a] == gt[b] and unit[a] == unit[b]))
        cov["U_os_pairs_same_unit"] = int(sum(1 for a, b in cp if a != b and unit[a] == unit[b]))
        out["coverage"][tag] = cov
    json.dump(out, open(f"{OUT}/c0_e{e}{tag_f}.json", "w"), indent=1, default=int)
    log("wrote", f"{OUT}/c0_e{e}{tag_f}.json")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else None)
