"""Write the image pairs G-on needs (s0 ep20 candidates + the R1 answered pairs) that the cache lacks, and split them in N shard files.  usage: prep_pairs.py <cache_dir> <out_dir> <nshard>"""
import sys, os, json
import numpy as np
V = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, V)
from infra.lf_feature import LFCache, keys_of, SHIFT
cdir, od, ns = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(od, exist_ok=True)
z = np.load("/bhallukah/dd25007/phaseK/dump/replay/s0_ep20/dump/merge_state_s0_epoch20.npz"); pr = z["cand_pairs"]; med = z["medoid"]
q1 = [json.loads(l) for l in open("/bhallukah/dd25007/phaseE1/runs/M_FU/s0/logs/merge_fuse/questions_epoch10.jsonl")]
k = np.unique(np.concatenate([keys_of(np.stack([med[pr[:, 0]], med[pr[:, 1]]], 1)), keys_of(np.array([[x["img_a"], x["img_b"]] for x in q1]))]))
c = LFCache(cdir); _, found = c.lookup(k); miss = k[~found]; print("needed", len(k), "in cache", int(found.sum()), "missing", len(miss))
rng = np.random.default_rng(0); miss = miss[rng.permutation(len(miss))]           # shuffled so the shards have equal load
for i in range(ns): np.save(f"{od}/todo_shard{i}.npy", np.stack([miss[i::ns] >> SHIFT, miss[i::ns] & ((1 << SHIFT) - 1)], 1))
json.dump(dict(needed=int(len(k)), in_cache=int(found.sum()), missing=int(len(miss)), nshard=ns), open(f"{od}/prep.json", "w"))
