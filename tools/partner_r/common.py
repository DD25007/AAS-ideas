"""Phase Q common: the repo's own dataset objects (model loader stubbed, gallery from the repo's cache); the code tree is the one this file lives in."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ["HITL_GALLERY_CACHE"] = "/storage/dd25007/AAS-ideas/.cache/gallery"
DATAROOT = "/storage/dd25007/AAS-ideas/dataroot"
POOL = "/storage/dd25007/AAS-ideas/tools/fragment_sim/data/pool.npz"


def get_dataset():
    import spcl.datasets.wildlife as W
    W.get_model = lambda *a, **k: None          # a gallery-cache miss would call the feature extractor on None and fail
    from train_al import get_data
    return get_data("wildlife", DATAROOT, "combined", 0, 102)
