"""Seed the V1 LF cache with LF0's stored matcher output (210,982 image pairs; same matcher, same parameters) -- only run if verify_lf0.json shows exact equality on the sample.
usage: seed_lf_cache.py <cache_dir>"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from infra.lf_feature import keys_of
d = sys.argv[1]; os.makedirs(d, exist_ok=True); z = np.load("/bhallukah/dd25007/phaseLF0/lf_scores.npz"); k = keys_of(z["img_pairs"]); assert len(np.unique(k)) == len(k)
np.savez(f"{d}/chunk_lf0_seed.npz", key=k, n_matches=z["n_matches"], n_inliers=z["n_inliers"]); print("seeded", len(k))
