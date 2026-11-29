"""E2.1 side check: of the logged question medoid images that differ from the medoid recomputed from the float16 bank, how many are in units of size 2 (an exact tie of the two members' distance to the centroid)?"""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L
import numpy as np
P = L.pool(); bad = collections.Counter(); allq = collections.Counter()
for arm in L.ARMS:
    for s in L.SEEDS:
        for ep in L.EPOCHS:
            q = L.questions(arm, s, ep); rb = L.rebuild(P, L.load_labels(arm, s, ep), L.load_bank(arm, s, ep)); g = rb["g"]
            for x in q:
                for u, im in ((x["unit_a"], x["img_a"]), (x["unit_b"], x["img_b"])):
                    sz = int(min(rb["size"][u], 3)); allq[sz] += 1
                    if g["medoid"][u] != im: bad[sz] += 1
print("mismatching medoid images by unit size (1, 2, >=3):", dict(bad), " all asked medoid images:", dict(allq))
