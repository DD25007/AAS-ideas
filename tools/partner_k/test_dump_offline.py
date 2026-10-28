"""CPU test of the dump path (infra/merge_dump.py + the hooks in infra/merge_fuse.cycle_step) on the saved E1 state s0 ep20: cycle_step with and without the dump gives identical answers/qlog,
and the written npz has every key.  Uses the E3 test-bed inputs (float16 bank, CPU rerank), so the questions are NOT the run's; this only tests the plumbing."""
import sys, types, os, tempfile, json
K = "/storage/dd25007/AAS-ideas-k"; sys.path.insert(0, K)
import infra.merge_fuse as MF, infra.merge_oracle as MO, infra.merge_dump as MD
sys.path.insert(0, K + "/tools/partner_e3"); sys.path.insert(0, K + "/tools/partner_e2")
import e3lib as E, e2lib as L, numpy as np
P = L.pool(); S = E.State(P, 0, 20)
D = np.load(f"{L.E2D}/rerank/M_FU_s0_ep20.npy")
tmp = tempfile.mkdtemp(dir="/bhallukah/dd25007/phaseK")
args = types.SimpleNamespace(al_offset=0, eval_step=10, merge_queries="fuse_u", merge_cycles="1,2,3,4", merge_q_per_cycle=300, human_pair_cap=None, merge_routing="off", merge_state_dir=None,
                             logs_dir=tmp + "/a", dump_merge_state=None, train_seed=0)
# put the history file of cycle 1 where cycle_step looks for it
os.makedirs(args.logs_dir + "/merge_fuse"); S.H0.save(args.logs_dir + "/merge_fuse/hist_epoch10.npz")
ml, cl = [tuple(x) for x in S.ml_b], [tuple(x) for x in S.cl_b]
a0, st0 = MF.cycle_step(args, 20, S.labels, S.bank, list(ml), list(cl), P["gt"], P["ds"], P["ds_names"], P["species_img"], D, P["dino"], (0, 0))
args2 = types.SimpleNamespace(**dict(vars(args), logs_dir=tmp + "/b", dump_merge_state=tmp + "/dump"))
os.makedirs(args2.logs_dir + "/merge_fuse"); S.H0.save(args2.logs_dir + "/merge_fuse/hist_epoch10.npz")
MD.enable(args2); MD.begin_epoch(20)
MD.put("dbscan_raw", S.labels); MD.rng("before")
a1, st1 = MF.cycle_step(args2, 20, S.labels, S.bank, list(ml), list(cl), P["gt"], P["ds"], P["ds_names"], P["species_img"], D, P["dino"], (0, 0))
MD.finish(args2, 20, 2, ml + [(a, b) for a, b, s in a1 if s], cl)
assert a0 == a1 and st0["order_sha256"] == st1["order_sha256"], "dump changed the questions"
ql0 = [json.loads(l) for l in open(args.logs_dir + "/merge_fuse/questions_epoch20.jsonl")]; ql1 = [json.loads(l) for l in open(args2.logs_dir + "/merge_fuse/questions_epoch20.jsonl")]
assert ql0 == ql1
z = np.load(tmp + "/dump/merge_state_s0_epoch20.npz")
print(sorted(z.files)[:60], len(z.files))
print("P first refit", z["score_n0"], z["score_P0"].shape, "cand", z["cand_pairs"].shape, z["cand_X"].shape, "q", z["q_p"][:3])
assert np.allclose(z["q_p"][~np.isnan(z["q_p"])], [q["p_same"] for q in ql1 if q["p_same"] is not None])
print("OK")
