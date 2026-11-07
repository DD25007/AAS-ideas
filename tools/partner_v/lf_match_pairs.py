"""LF0 matcher as a worker for the LF cache (Phase V1).  The matching code is LF0's `tools/partner_lf0/lf_match.py` (branch lf0-local-views, commit 15565c1), unchanged in what it computes:
ALIKED cached keypoints (aliked_native.h5) + stock LightGlue(features="aliked") (default filter threshold 0.1, default pruning / early stop), unbatched, n_inliers = OpenCV findFundamentalMat FM_RANSAC
(keypoints / longer side of their own image, ransacReprojThreshold 0.003, confidence 0.999, maxIters 2000, cv2.setRNGSeed(0) before every call, 0 when < 8 matches or no model).
usage: lf_match_pairs.py --pairs todo.npy --cache DIR [--shard i --nshard n] [--chunk 2000] [--verify-lf0 N]   (chunk files are written atomically and skipped on a restart)"""
import os, sys, time, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch, cv2, h5py

H5 = "/bhallukah/dd25007/HITL-ReID-idea1-cache/mv/cache/aliked_native.h5"
RANSAC = dict(thr=0.003, conf=0.999, iters=2000, seed=0, min_matches=8)
T0 = time.time()
def log(*a): print(f"[lf-match {time.time() - T0:8.1f}s]", *a, flush=True)


class Store:                                   # LF0's Store (whole h5 into RAM)
    def __init__(self, path, dev):
        f = h5py.File(path, "r"); assert (f["starts"][:] >= 0).all()
        self.kp = f["keypoints"][:]; self.desc = f["descriptors"][:]; self.sc = f["keypoint_scores"][:]
        self.starts, self.counts, self.size = f["starts"][:], f["counts"][:], f["image_size"][:]; f.close(); self.dev = dev

    def get(self, i):
        s, c = int(self.starts[i]), int(self.counts[i]); d = self.dev
        return {"keypoints": torch.from_numpy(self.kp[s:s + c]).unsqueeze(0).to(d), "descriptors": torch.from_numpy(self.desc[s:s + c]).unsqueeze(0).to(d),
                "keypoint_scores": torch.from_numpy(self.sc[s:s + c]).unsqueeze(0).to(d), "image_size": torch.from_numpy(self.size[i:i + 1]).to(d)}

    def kp_of(self, i): s, c = int(self.starts[i]), int(self.counts[i]); return self.kp[s:s + c]


def ransac_inliers(kp0, kp1, mt, sz0, sz1):
    if len(mt) < RANSAC["min_matches"]: return 0
    p0 = np.ascontiguousarray(kp0[mt[:, 0]], np.float64) / float(max(sz0)); p1 = np.ascontiguousarray(kp1[mt[:, 1]], np.float64) / float(max(sz1))
    cv2.setRNGSeed(RANSAC["seed"])
    F, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, RANSAC["thr"], RANSAC["conf"], RANSAC["iters"])
    if F is None or mask is None: return 0
    return int(mask.ravel().astype(bool).sum())


def start_smi_watch():
    """sample this process's nvidia-smi footprint every 5 s in a thread; returns a function giving the peak (MiB)"""
    import threading, subprocess
    pk = [0]; stop = threading.Event()
    def w():
        while not stop.is_set():
            o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            for l in o.splitlines():
                p, m = [x.strip() for x in l.split(",")]
                if int(p) == os.getpid(): pk[0] = max(pk[0], int(m))
            stop.wait(5)
    threading.Thread(target=w, daemon=True).start()
    return lambda: pk[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=2000); ap.add_argument("--verify-lf0", type=int, default=0); ap.add_argument("--out", default=None); a = ap.parse_args()
    smi_peak = start_smi_watch(); dev = "cuda"; from lightglue import LightGlue; from lightglue.utils import rbd
    ip = np.load(a.pairs).astype(np.int64)
    if a.nshard > 1: ip = ip[a.shard::a.nshard]
    store = Store(H5, dev); log("h5 in RAM", store.kp.shape, "pairs", len(ip))
    matcher = LightGlue(features="aliked").eval().to(dev)

    def one(i, j):
        f0, f1 = store.get(i), store.get(j)
        with torch.no_grad(): m = rbd(matcher({"image0": f0, "image1": f1}))
        mt = m["matches"].cpu().numpy().astype(np.int64)
        return len(mt), ransac_inliers(store.kp_of(i), store.kp_of(j), mt, store.size[i], store.size[j])

    if a.verify_lf0:                           # reproduce the stored LF0 counts on a random sample of LF0's own pairs
        z = np.load("/bhallukah/dd25007/phaseLF0/lf_scores.npz"); rng = np.random.default_rng(0); sel = rng.choice(len(z["img_pairs"]), a.verify_lf0, replace=False)
        nm = np.zeros(len(sel), int); ni = np.zeros(len(sel), int); t = time.time()
        for k, s in enumerate(sel): nm[k], ni[k] = one(*z["img_pairs"][s])
        r = dict(n=len(sel), matches_equal=int((nm == z["n_matches"][sel]).sum()), inliers_equal=int((ni == z["n_inliers"][sel]).sum()), max_abs_diff_matches=int(np.abs(nm - z["n_matches"][sel]).max()),
                 max_abs_diff_inliers=int(np.abs(ni - z["n_inliers"][sel]).max()), pairs_per_s=len(sel) / (time.time() - t), gpu=torch.cuda.get_device_name(0),
                 peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30, peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, nvidia_smi_peak_mib=smi_peak())
        import json; json.dump(r, open(a.out or a.cache + "/verify_lf0.json", "w"), indent=1); log(r); return
    done = set()
    import glob
    for f in glob.glob(os.path.join(a.cache, "chunk_*.npz")): done.update(np.load(f)["key"].tolist())
    keys = (np.minimum(ip[:, 0], ip[:, 1]) << 32) | np.maximum(ip[:, 0], ip[:, 1]); todo = [k for k in range(len(ip)) if int(keys[k]) not in done]
    log("already cached", len(ip) - len(todo), "to do", len(todo)); t = time.time(); n = 0
    for c0 in range(0, len(todo), a.chunk):
        idx = todo[c0:c0 + a.chunk]; nm = np.zeros(len(idx), np.int32); ni = np.zeros(len(idx), np.int32)
        for k, q in enumerate(idx):
            i, j = int(min(ip[q])), int(max(ip[q])); nm[k], ni[k] = one(i, j)
        fn = os.path.join(a.cache, f"chunk_{os.getpid()}_{int(time.time())}_{c0 // a.chunk:05d}.npz")
        np.savez(fn + ".tmp.npz", key=keys[idx], n_matches=nm, n_inliers=ni); os.replace(fn + ".tmp.npz", fn); n += len(idx)
        log(f"{n}/{len(todo)} done, {n / (time.time() - t):.2f} pairs/s")
    import json; r = dict(pairs=n, seconds=time.time() - t, pairs_per_s=n / max(time.time() - t, 1e-9), peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30, nvidia_smi_peak_mib=smi_peak(), gpu=torch.cuda.get_device_name(0), shard=a.shard, nshard=a.nshard)
    json.dump(r, open(os.path.join(a.cache, f"done_{os.getpid()}.json"), "w")); log("finished", r)


if __name__ == "__main__":
    main()
