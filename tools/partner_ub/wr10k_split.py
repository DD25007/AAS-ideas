"""Phase UB: the one place the six adapters get the WildlifeReID-10k split from. It only calls our repo's own split code (train_al.get_data -> spcl/datasets/wildlife.py, split-seed 0,
partition-seed 102, gallery from the repo's cache), so every base sees exactly the pool / query / gallery lists our SpCL runs see.
  pool    = dataset.train   (20,565 images, the training set of every arm; level L0)
  query   = dataset.query   (7,626)      gallery = dataset.gallery (8,630)
  every entry = (absolute path, identity, camera id); the camera id is 0 for every image (spcl/datasets/wildlife.py:131: 'don't have camid information use 0 for all').
The GROUND-TRUTH identity in `pool` entries is carried for the evaluation and for the answer key only; no base's training code may read it (the adapters hand the bases pid = -1 for the pool, see wr10k_dataset()).
"""
import os, sys, hashlib
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ.setdefault("HITL_GALLERY_CACHE", os.environ.get("UB_GALLERY_CACHE", "/storage/dd25007/AAS-ideas/.cache/gallery"))      # dgx-b200: UB_* overrides (unset = airawat)
DATAROOT = os.environ.get("UB_DATA_ROOT", "/storage/dd25007/AAS-ideas/dataroot")
EXPECT = dict(pool=20565, query=7626, gallery=8630)


def load_ours(split_seed=0, partition_seed=102):
    """our repo's dataset object, built exactly as tools/partner_r/common.get_dataset does (a gallery-cache miss would need the feature extractor, so the model loader is stubbed to None and a miss fails loudly)"""
    import spcl.datasets.wildlife as W
    W.get_model = lambda *a, **k: None          # process_split calls it unconditionally; on a gallery-cache hit the model is never used (a miss fails loudly in DeepFeatures(None))
    from train_al import get_data
    return get_data("wildlife", DATAROOT, "combined", split_seed, partition_seed)


def lists(ds):
    return dict(pool=list(ds.train), query=list(ds.query), gallery=list(ds.gallery), images_dir=ds.dataset_dir)


def rel(p, root): return os.path.relpath(p, root)


def sha_paths(entries, root):
    """sha256 of the sorted relative paths (one per line) -- the G-data fingerprint"""
    return hashlib.sha256("\n".join(sorted(rel(e[0], root) for e in entries)).encode()).hexdigest()


def fingerprints(ds=None):
    ds = ds or load_ours(); L = lists(ds); root = L["images_dir"]
    return {k: dict(n=len(L[k]), sha256=sha_paths(L[k], root), cams=sorted(set(e[2] for e in L[k]))) for k in ("pool", "query", "gallery")}, L


if __name__ == "__main__":
    import json
    fp, L = fingerprints(); print(json.dumps(fp, indent=1)); print("images_dir", L["images_dir"])
    assert all(fp[k]["n"] == EXPECT[k] for k in EXPECT), "counts differ from 20,565 / 7,626 / 8,630"
