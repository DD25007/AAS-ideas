"""Duplicate robustness: re-evaluate the final models (checkpoint_50) of C0 seeds 0-3 and M_FU seeds 0-3 with the standard evaluation (utils.get_evaluation_results), once as-is and once with
the duplicate-affected CatIndividualImages QUERY images removed (gallery unchanged).  Read-only on all runs; writes only under --out.
Gate: the as-is result must reproduce the run's logged final per-dataset mAPs and micro mAP exactly (M_FU: float64 equality with evaluation_metrics_52.json / micro_metrics_52.json, which
hold the full-precision values of the run's own final test; C0: the 4-decimal values of the final table in /bhallukah/dd25007/phaseA/final_map_per_dataset.json, which is all the C0 logs
print).  On a mismatch the job writes STOP.txt and exits before any removed-version evaluation.
usage (one card, under the slot lock via run_dup_eval.sh): dup_eval.py --out DIR [--runs C0_s0,M_FU_s0,...]"""
import os, sys, json, time, argparse, collections, copy, hashlib
os.environ.setdefault("HF_HUB_OFFLINE", "1")
REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
import numpy as np, torch
T0 = time.time()
def log(*a): print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)

DUP = "/bhallukah/dd25007/dupcheck"
C0_DIR = "/bhallukah/dd25007/archive/idea-1/runs/C0_consam_det"
E1_DIR = "/bhallukah/dd25007/phaseE1/runs/M_FU"
CAT = "CatIndividualImages"
RUNS = {f"C0_s{s}": dict(ckpt=f"{C0_DIR}{'' if s == 0 else f'/s{s}'}/logs/checkpoint_50.pth.tar", best=f"{C0_DIR}{'' if s == 0 else f'/s{s}'}/logs/model_best.pth.tar") for s in range(4)}
RUNS.update({f"M_FU_s{s}": dict(ckpt=f"{E1_DIR}/s{s}/logs/checkpoint_50.pth.tar", best=f"{E1_DIR}/s{s}/logs/model_best.pth.tar",
                                 evdir=f"{E1_DIR}/s{s}/logs/wildlife/combined/evaluation") for s in range(4)})


def removal_set():
    """Cat query images in a byte-identical group (a) with more than one identity (any split mix), or (b) with a single identity that crosses splits.  Paths are the absolute dataset paths."""
    S = json.load(open(f"{DUP}/splits.json")); H = json.load(open(f"{DUP}/sha256.json"))
    groups = collections.defaultdict(list)
    for sp, k in (("pool", "train"), ("gallery", "gallery"), ("query", "query")):
        for p, pid in S[k]: groups[H[p]].append((sp, p, pid))
    rem, why = {}, collections.Counter()
    for sh, g in groups.items():
        if len(g) < 2: continue
        ids = {pid for _, _, pid in g}; sps = {sp for sp, _, _ in g}
        if len(ids) > 1: kind = "multi_identity"
        elif len(sps) > 1: kind = "single_identity_cross_split"
        else: continue
        for sp, p, pid in g:
            if sp == "query":
                assert f"/images/{CAT}/" in p, p
                rem[p] = kind; why[kind] += 1
    return rem, dict(why)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--runs", default=",".join(RUNS)); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and os.environ.get("PYTHONHASHSEED") == "0", "export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8"
    import train_al
    from infra import determinism as _det
    from spcl.utils.serialization import load_checkpoint
    from wildlife_tools.features import DeepFeatures
    from wildlife_tools.data import WildlifeDataset
    from utils import get_evaluation_results
    args = argparse.Namespace(deterministic=True, stage_log=False, logs_dir=f"{a.out}/_det", arch="resnet50", features=0, dropout=0.0)
    os.makedirs(args.logs_dir, exist_ok=True); _det.enable(args)                  # the same switches as the training runs' --deterministic
    ds = train_al.get_data("wildlife", f"{REPO}/dataroot", subset="combined", split_seed=0)
    log("dataset", len(ds.train), len(ds.gallery), len(ds.query), "| query metadata rows", len(ds.default_query.metadata), "closed", len(ds.default_closed_query.metadata))
    # ---------------------------------------------------------------- the set of query images to remove
    rem, why = removal_set()
    qm = ds.default_query.metadata; cm = ds.default_closed_query.metadata
    qabs = [os.path.join(ds.image_root, p) for p in qm["path"]]; cabs = [os.path.join(ds.image_root, p) for p in cm["path"]]
    assert set(qabs) == {p for p, _ in json.load(open(f"{DUP}/splits.json"))["query"]}, "query set differs from the dup_check split"
    keep_q = np.array([p not in rem for p in qabs]); keep_c = np.array([p not in rem for p in cabs])
    info = dict(n_removed_query=int((~keep_q).sum()), n_removed_closed_query=int((~keep_c).sum()), by_kind=why, n_query=len(qabs), n_closed_query=len(cabs),
                n_cat_query=int((qm["dataset"] == CAT).sum()), n_cat_closed_query=int((cm["dataset"] == CAT).sum()), removed_other_datasets=int((~keep_q & (qm["dataset"] != CAT).values).sum()),
                n_gallery=len(ds.default_gallery.metadata), removed_set_sha256=hashlib.sha256("\n".join(sorted(rem)).encode()).hexdigest())
    assert len(rem) == info["n_removed_query"] and info["removed_other_datasets"] == 0
    json.dump(info, open(f"{a.out}/removal_info.json", "w"), indent=1); log("removal", info)
    view = copy.copy(ds)                                                          # gallery objects shared and unchanged
    view.default_query = WildlifeDataset(metadata=qm[keep_q], root=ds.image_root, transform=ds.test_transform)
    view.default_closed_query = WildlifeDataset(metadata=cm[keep_c], root=ds.image_root, transform=ds.test_transform)
    assert view.default_gallery is ds.default_gallery
    names = list(ds.csv["dataset"].unique())
    C0T = json.load(open("/bhallukah/dd25007/phaseA/final_map_per_dataset.json"))
    t_job = time.time()
    for run in a.runs.split(","):
        outp = f"{a.out}/{run}.json"
        if os.path.exists(outp): log(run, "done already"); continue
        R = RUNS[run]; log("=====", run, R["ckpt"])
        ck = load_checkpoint(R["ckpt"]); bst = load_checkpoint(R["best"])
        same_best = all(torch.equal(ck["state_dict"][k], bst["state_dict"][k]) for k in ck["state_dict"]) and set(ck["state_dict"]) == set(bst["state_dict"])
        model = train_al.create_model(args); model.load_state_dict(ck["state_dict"]); model.eval()
        ext = DeepFeatures(model, device="cuda:0", num_workers=a.workers, batch_size=32)
        res = {}
        for tag, dsobj in (("as_is", ds), ("removed", view)):
            folder = f"{a.out}/_eval/{run}/{tag}"; os.makedirs(folder, exist_ok=True)
            t = time.time(); r = get_evaluation_results(ext, dsobj, folder, 49 if tag == "as_is" else 99)
            ep = 50 if tag == "as_is" else 100
            micro = json.load(open(f"{folder}/micro_metrics_{ep}.json")); per = json.load(open(f"{folder}/evaluation_metrics_{ep}.json"))["mAP"]      # the function returns the micro results only; the per-dataset values are in the file it writes
            assert len(per) == len(names) and float(r["mAP"]) == micro["mAP"]            # get_evaluation_results returns the micro results
            res[tag] = dict(micro=micro["mAP"], per_dataset=dict(zip(names, [float(x) for x in per])), micro_all=micro, seconds=time.time() - t,
                            n_query=len(dsobj.default_query.metadata), n_closed_query=len(dsobj.default_closed_query.metadata))
            log(run, tag, f"micro {micro['mAP']:.6f} macro {float(np.mean(per)):.6f} Cat {res[tag]['per_dataset'][CAT]:.6f} ({res[tag]['seconds']:.0f}s)")
            if tag == "as_is":                                                    # ---- the gate: reproduce the logged final numbers
                if run.startswith("M_FU"):
                    lm = json.load(open(f"{R['evdir']}/micro_metrics_52.json"))["mAP"]; le = json.load(open(f"{R['evdir']}/evaluation_metrics_52.json"))["mAP"]
                    l49 = json.load(open(f"{R['evdir']}/micro_metrics_50.json"))["mAP"]
                    logged = dict(micro=lm, per_dataset=dict(zip(names, le)), micro_epoch49=l49, source="evaluation_metrics_52.json / micro_metrics_52.json (full precision)")
                    ok = res[tag]["micro"] == lm and all(res[tag]["per_dataset"][n] == v for n, v in zip(names, le))
                    maxdiff = max([abs(res[tag]["micro"] - lm)] + [abs(res[tag]["per_dataset"][n] - v) for n, v in zip(names, le)])
                else:
                    c = C0T[run]; logged = dict(micro=c["micro"], per_dataset=c["mAP"], source=f"phaseA/final_map_per_dataset.json (4 decimals; src {c['src']})")
                    ok = round(res[tag]["micro"], 4) == c["micro"] and all(round(res[tag]["per_dataset"][n], 4) == c["mAP"][n] for n in names)
                    maxdiff = max([abs(round(res[tag]["micro"], 4) - c["micro"])] + [abs(round(res[tag]["per_dataset"][n], 4) - c["mAP"][n]) for n in names])
                res["gate"] = dict(reproduced=bool(ok), max_abs_diff=maxdiff, logged=logged, checkpoint_50_equals_model_best=bool(same_best))
                log(run, "GATE as-is reproduces the logged final numbers:", ok, "max |diff|", maxdiff, "| checkpoint_50 == model_best:", same_best)
                if not ok:
                    json.dump(res, open(f"{a.out}/{run}.FAILED.json", "w"), indent=1)
                    open(f"{a.out}/STOP.txt", "w").write(f"{run}: the as-is evaluation does not reproduce the logged final numbers (max |diff| {maxdiff})\n"); log("STOP: gate failed"); sys.exit(7)
        res["info"] = info; res["card_seconds_this_model"] = time.time() - t
        json.dump(res, open(outp, "w"), indent=1)
        del model, ext; torch.cuda.empty_cache()
        log("card-held so far (this process)", f"{(time.time() - t_job) / 3600:.2f} h")
    log("all done; card-held", f"{(time.time() - t_job) / 3600:.2f} h")


if __name__ == "__main__": main()
