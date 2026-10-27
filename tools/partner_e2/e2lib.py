"""Phase E2 shared code (CPU only; diagnosis, ground truth may be used).  Reads the E1 runs' per-question logs, histories, fit logs and saved per-cycle states:
  <E1>/runs/<arm>/s<seed>/logs/merge_fuse/{questions_epoch<E>.jsonl, hist_epoch<E>.npz}      (per-question log, accumulated feature rows)
  <E1>/state/<arm>_s<seed>/epoch<E>/{labels_pre_merge.npy, memory_bank_f16.npy, models.pkl, fits.json}
  <E1>/runs/<arm>/s<seed>/logs/resume_epoch<E>.pth                                             (ML/CL lists after the cycle's merge answers; extracted once to <E2>/cache)
`labels_pre_merge.npy` is what the merge step received: the pseudo labels AFTER the cycle's ConSam re-clustering, BEFORE the merge answers.  `memory_bank_f16.npy` is the
L2-normalised memory bank at the merge step rounded to float16 (so features recomputed from it differ from the in-run float32 ones by the rounding).  The rerank matrix of
the run is NOT saved (it needs a GPU): the feature `minlink_rerank` of the asked pairs is taken from the history rows."""
import os, sys, json, pickle, collections, csv
sys.path.insert(0, "/storage/dd25007/AAS-ideas"); sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e0"); sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_d1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
from infra import merge_oracle as MO
from infra import merge_fuse as MF
from sim_d1 import pool_meta

E1 = "/bhallukah/dd25007/phaseE1"; E2D = "/bhallukah/dd25007/phaseE2"; D3 = "/bhallukah/dd25007/phaseD3"
ARMS = ("M_FU", "M_FR"); EPOCHS = (10, 20, 30, 40); SEEDS = (0, 1, 2, 3)
CYCLE = {10: 1, 20: 2, 30: 3, 40: 4}
C0_TOTAL = {0: 67358, 1: 68413, 2: 66129, 3: 67358}


def pool():
    m = pool_meta(); G, dset = m["G"], m["dset"]
    gt = np.unique(G, return_inverse=True)[1]; ds_names = sorted(set(dset.tolist())); ds = np.unique(dset, return_inverse=True)[1]
    rows = list(csv.DictReader(open("/bhallukah/dd25007/phaseA/pool_sorted.csv")))
    assert len(rows) == len(dset) and all(r["dataset"] == d for r, d in zip(rows, dset))
    species_img = np.array([r["species"] for r in rows])
    assert (species_img == np.load(MF.SPECIES_DEFAULT)).all()
    dino = np.load(D3 + "/dino_pool.npy")
    return dict(gt=gt, G=G, dset=dset, ds=ds, ds_names=ds_names, species_img=species_img, dino=dino)


def rundir(arm, s):
    return f"{E1}/runs/{arm}/s{s}" if arm in ARMS else f"{D3}/runs/{arm}/s{s}"


def statedir(arm, s, ep):
    return f"{E1}/state/{arm}_s{s}/epoch{ep}"


def questions(arm, s, ep):
    return [json.loads(l) for l in open(f"{rundir(arm, s)}/logs/merge_fuse/questions_epoch{ep}.jsonl")]


def hist(arm, s, ep):
    return MF.History.load(f"{rundir(arm, s)}/logs/merge_fuse/hist_epoch{ep}.npz")


def resume_cache(arm, s, ep):
    """ml_pairs, cl_pairs (after the cycle's merge answers) and memory_labels (labels after the merge step and the re-clustering) of resume_epoch<ep>.pth, extracted once"""
    p = f"{E2D}/cache/{arm}_s{s}_ep{ep}.npz"
    if not os.path.exists(p):
        import torch
        os.makedirs(os.path.dirname(p), exist_ok=True)
        r = torch.load(f"{rundir(arm, s)}/logs/resume_epoch{ep}.pth", map_location="cpu", weights_only=False)
        np.savez(p + ".tmp.npz", ml=np.array(r["ml_pairs"], dtype=np.int64).reshape(-1, 2), cl=np.array(r["cl_pairs"], dtype=np.int64).reshape(-1, 2), labels_post=r["memory_labels"].numpy())
        os.replace(p + ".tmp.npz", p)
    z = np.load(p)
    return z["ml"], z["cl"], z["labels_post"]


def records(arm, s):
    """per-cycle [record] entries (after_merge) from the attempt logs, with the merge stats folded in (tools/partner_d2/evaluate.records_from_logs)"""
    import importlib.util
    sp = importlib.util.spec_from_file_location("eval_d2", "/storage/dd25007/AAS-ideas/tools/partner_d2/evaluate.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m.records_from_logs(rundir(arm, s))["cycles"]


def rebuild(P, labels, bank, k_nn=20):
    """units, centroid / DINOv2 cosines, ranks, candidate pool and the 6 label-free-and-rerank-free features, exactly as infra/merge_fuse._ask_fuse does them (single-threaded BLAS)"""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        g = MO.unit_geometry(labels, bank, P["ds"])
        members, udom, U = g["members"], g["udom"], g["U"]
        usp = MF.unit_species(members, P["species_img"]); size = np.array([len(m) for m in members])
        dc = np.stack([P["dino"][m].mean(0) for m in members]); dc /= np.linalg.norm(dc, axis=1, keepdims=True)
        cm = g["cent"] @ g["cent"].T; cd = dc @ dc.T
        nb_mem, nb_dino = MF.neighbours(cm, udom, k_nn), MF.neighbours(cd, udom, k_nn)
        cand = MF.pair_set(nb_mem) | MF.pair_set(nb_dino)
        pairs = np.array(sorted(cand), dtype=np.int64)
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0], -cm[pairs[:, 0], pairs[:, 1]]))]
        Rm, Rd = MF.full_ranks(cm, udom), MF.full_ranks(cd, udom)
        u, v = pairs[:, 0], pairs[:, 1]
        rm = np.minimum(Rm[u, v], Rm[v, u]); rd = np.minimum(Rd[u, v], Rd[v, u])
        X6 = np.stack([cm[u, v], cd[u, v], np.log(rm), np.log(rd), np.log(np.minimum(size[u], size[v])), np.log(np.maximum(size[u], size[v]))], 1).astype(np.float64)
    in_mem = np.zeros(len(pairs), bool)
    mem_set = MF.pair_set(nb_mem)
    for i, (a, b) in enumerate(pairs.tolist()):
        in_mem[i] = (a, b) in mem_set
    return dict(g=g, usp=usp, size=size, cm=cm, cd=cd, pairs=pairs, X6=X6, sp_pair=usp[pairs[:, 0]], key2i={(int(a), int(b)): i for i, (a, b) in enumerate(pairs.tolist())}, in_mem=in_mem, Rm=Rm, Rd=Rd)


def load_bank(arm, s, ep):
    return np.load(statedir(arm, s, ep) + "/memory_bank_f16.npy").astype(np.float32)


def load_labels(arm, s, ep):
    return np.load(statedir(arm, s, ep) + "/labels_pre_merge.npy")


def sp_list_of(fits):
    return sorted(k[3:] for k in fits[-1]["pooled_coef"] if k.startswith("sp="))
