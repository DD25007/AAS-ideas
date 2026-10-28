"""AAS U_os check, M_FU seed 0: coverage of the needed merges (D1 fragments) by the cycle's merge questions.  CPU only, read-only.
State = E1's saved labels_pre_merge.npy (pseudo-labels after the cycle's ConSam answers, BEFORE the merge answers; exactly what the merge step received) and the per-question log
questions_epoch<e>.jsonl (img_a, img_b, answer).  A fragment (D1: dataset, GT identity g, non-largest unit holding g, partners = other units of the dataset holding g) is covered by a
question when the question's two images lie in the fragment's unit and in one of its partners.  usage: mfu_cover.py [arm=M_FU] [seed=0]"""
import os, sys, json, collections
os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "tools", "partner_d1"))
import numpy as np
import common as D1C
import frag as D1F

E1 = "/bhallukah/dd25007/phaseE1"; OUT = "/bhallukah/dd25007/aas_uos"


def main(arm="M_FU", seed=0):
    meta = D1C.pool_meta(); G, dset = meta["G"], meta["dset"]; gt = np.asarray(G); ds_names = sorted(set(dset.tolist()))
    res = {}
    for e in (10, 20, 30, 40):
        P = np.load(f"{E1}/state/{arm}_s{seed}/epoch{e}/labels_pre_merge.npy")
        feat = np.load(f"{E1}/state/{arm}_s{seed}/epoch{e}/memory_bank_f16.npy").astype(np.float32)
        feat /= np.linalg.norm(feat, axis=1, keepdims=True)
        qs = [json.loads(l) for l in open(f"{E1}/runs/{arm}/s{seed}/logs/merge_fuse/questions_epoch{e}.jsonl")]
        u = D1F.units_of(P, feat, dset); rows = D1F.fragment_rows(u, gt, dset, ds_names); unit = u["unit"]
        # the question log's unit ids are the ids of unit_geometry on these labels; check against the images
        assert all(unit[q["img_a"]] == q["unit_a"] and unit[q["img_b"]] == q["unit_b"] for q in qs), "unit ids of the log differ from np.unique(labels) ids"
        asked = collections.defaultdict(list)
        for q in qs:
            asked[(unit[q["img_a"]], unit[q["img_b"]])].append(q["answer"]); asked[(unit[q["img_b"]], unit[q["img_a"]])].append(q["answer"])
        cov = same = 0
        for r in rows:
            ans = [a for p in r["partners"] for a in asked.get((r["unit"], p), [])]
            cov += bool(ans); same += any(ans)
        fp = sum(len(r["partners"]) for r in rows)
        fpc = sum(1 for r in rows for p in r["partners"] if (r["unit"], p) in asked)
        par = {}
        def find(x):
            while par.setdefault(x, x) != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        deliv = 0
        for q in qs:
            a, b = q["img_a"], q["img_b"]
            if gt[a] != gt[b] or unit[a] == unit[b]: continue
            ra, rb = find((int(gt[a]), int(unit[a]))), find((int(gt[a]), int(unit[b])))
            if ra != rb: par[ra] = rb; deliv += 1
        # the 'same' answers should all be GT-same medoid pairs of units that share an identity
        res[e] = dict(units=int(u["U"]), needed_merges=len(rows), questions=len(qs), questions_same=int(sum(q["answer"] for q in qs)),
                      distinct_unit_pairs_asked=len({(min(a, b), max(a, b)) for a, b in asked}), fragments_covered=cov, fragments_covered_with_same_answer=same, fragment_partner_pairs=fp, fragment_partner_pairs_covered=fpc, merges_deliverable=deliv, answers_equal_gt=all(bool(q['answer']) == bool(gt[q['img_a']] == gt[q['img_b']]) for q in qs),
                      scorers=dict(collections.Counter(q["scorer"] for q in qs)), in_pool=int(sum(bool(q["in_pool"]) for q in qs)))
        print(e, res[e], flush=True)
    json.dump(res, open(f"{OUT}/{arm}_s{seed}_cover.json", "w"), indent=1)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["M_FU"]), seed=int(sys.argv[2]) if len(sys.argv) > 2 else 0)
