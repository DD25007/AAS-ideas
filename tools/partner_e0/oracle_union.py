"""E0 extra (interpretation only): ORACLE_U = the ground-truth-ordered ceiling on the UNION candidate list (c): candidate pairs sharing a GT identity first (centroid order inside), then
the other union pairs in centroid order.  Same loop, same states; compare with ORACLE on list (a) (the D3 / D1.6 oracle) and with FUSE_U."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e0lib import *
out = {}
for s in range(4):
    st = load_state(s); g = st["g"]; U, udom = g["U"], g["udom"]
    cu = pair_set(neighbours(st["cm"], udom, 20)) | pair_set(neighbours(st["cd"], udom, 20))
    pairs = np.array(sorted(cu)); o = np.lexsort((pairs[:, 1], pairs[:, 0], -st["cm"][pairs[:, 0], pairs[:, 1]])); pairs = pairs[o]
    ident = [set(st["gt"][m].tolist()) for m in g["members"]]
    share = np.array([bool(ident[a] & ident[b]) for a, b in pairs.tolist()])
    order = [(int(a), int(b), (int(a), int(b))) for a, b in np.concatenate([pairs[share], pairs[~share]]).tolist()]
    L = DynLoop(st); snap = L.run(order)
    out[s] = {str(q): dict(recovered=sum(snap[q]["recovered"].values()) / sum(st["S"]["need"].values()), wasted=snap[q]["wasted"] / snap[q]["queries"]) for q in QS}
    out[s]["pairs_sharing_identity"] = int(share.sum()); out[s]["union_pairs"] = len(pairs)
    print(s, {q: round(100 * out[s][str(q)]["recovered"], 1) for q in QS}, out[s]["pairs_sharing_identity"], out[s]["union_pairs"], flush=True)
json.dump(out, open(f"{E0}/out/oracle_union.json", "w"), indent=1)
m = {q: np.mean([out[s][str(q)]["recovered"] for s in range(4)]) for q in QS}; print("mean", {q: round(100 * v, 1) for q, v in m.items()})
