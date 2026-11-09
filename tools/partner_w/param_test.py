"""Phase W CPU test: on one K-R state (seed, epoch) infra.merge_fuse.ask_fuse with first_n / every = None gives exactly the same questions, answers and scores as with the explicit
defaults 1250 / 250 (the flag-off path = the M_FU path), and a scaled call (first_n, every, q_max given) runs.  usage: param_test.py <seed> <epoch>"""
import sys
sys.path.insert(0, "/storage/dd25007/AAS-ideas-w/tools/partner_cr"); sys.path.insert(0, "/storage/dd25007/AAS-ideas-w")
import os; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import crlib as C                                      # imports `infra` from the CR worktree first (identical to M_FU's); this test needs W's infra:
import importlib, infra.merge_fuse as _mf
sys.modules.pop("infra.merge_fuse"); sys.modules.pop("infra.merge_oracle"); sys.modules.pop("infra")
sys.path.insert(0, "/storage/dd25007/AAS-ideas-w"); import infra.merge_fuse as MFW
assert MFW.__file__.startswith("/storage/dd25007/AAS-ideas-w/"), MFW.__file__
from crlib import KL, np, json
s, ep = int(sys.argv[1]), int(sys.argv[2]); S = KL.KState(s, ep); P = S.P
def run(**kw):
    q = kw.pop("q", 1250)
    out = MFW.ask_fuse(S.labels, S.bank, S.ml_b, S.cl_b, P["gt"], P["ds"], P["ds_names"], P["species_img"], S.rerank, P["dino"], S.hist, q, selection="full", route=None, k_nn=20, cycle=S.cycle, **kw)
    return out
a = run(); b = run(first_n=1250, every=250)
same = lambda x, y: x["qlog"] == y["qlog"] and x["answers"] == y["answers"]
res = dict(seed=s, epoch=ep, n=len(a["qlog"]), none_equals_explicit_defaults=bool(same(a, b)))
logged = S.q
res["matches_logged_questions"] = bool(len(a["qlog"]) == len(logged["q_unit_a"]) and (np.array([x["unit_a"] for x in a["qlog"]]) == logged["q_unit_a"]).all() and (np.array([x["unit_b"] for x in a["qlog"]]) == logged["q_unit_b"]).all()
                                       and (np.array([x["answer"] for x in a["qlog"]]) == logged["q_answer"]).all())
c = run(first_n=2526, every=505, q=2526)
res["scaled_call"] = dict(n=len(c["qlog"]), stop=c["stop"], batches=sorted({x["batch"] for x in c["qlog"]})[:3], n_fits=len(c["fits"]))
res["PASS"] = bool(res["none_equals_explicit_defaults"] and res["matches_logged_questions"] and res["scaled_call"]["n"] == 2526)
json.dump(res, open(f"/bhallukah/dd25007/phaseW/gates/param_test_s{s}_ep{ep}.json", "w"), indent=1); print(json.dumps(res))
