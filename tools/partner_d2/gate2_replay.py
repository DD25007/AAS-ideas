"""D2.1 gate 2 (offline replay of the epoch-10 merge step): labels = the pre-merge NP3 output saved by --save-state (cc_call014), pre-merge ML/CL = the resume file's lists
minus the merge tails, features = resume_epoch10 memory bank (NOT the bank the run used at the merge step, which was not saved: approximate).
Prints how many of the asked questions are cross-dataset / self / implied, and the overlap with the logged run's questions."""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas")
import numpy as np, torch
from infra import merge_oracle as MO
run, state = "/bhallukah/dd25007/phaseD2/gates/g2_morc_s0", "/bhallukah/dd25007/phaseD2/gates/g2_state"
st = torch.load(f"{run}/logs/resume_epoch10.pth", map_location="cpu", weights_only=False)
ml = [tuple(map(int, p)) for p in st["ml_pairs"]]; cl = [tuple(map(int, p)) for p in st["cl_pairs"]]
ns, nd = 1119, 131
logged = {frozenset(p) for p in ml[len(ml) - ns:] + cl[len(cl) - nd:]}
pre_ml, pre_cl = ml[:len(ml) - ns], cl[:len(cl) - nd]
labels = np.load(f"{state}/cc_call014_DBSCAN_epoch10.npz")["labels_out"]
feats = torch.nn.functional.normalize(st["memory_features"].float(), dim=1).numpy()
pool = np.load("/storage/dd25007/AAS-ideas/tools/fragment_sim/data/pool.npz"); gt = np.unique(pool["pid"], return_inverse=True)[1]; ds = np.unique(pool["dset"], return_inverse=True)[1]
ans, stt = MO.ask(labels, feats, pre_ml, pre_cl, gt, ds, 1250)
cross = sum(1 for a, b, _ in ans if ds[a] != ds[b]); got = {frozenset((a, b)) for a, b, _ in ans}
res = dict(asked=len(ans), same=stt["same"], different=stt["different"], cross_dataset=cross, self_pairs=sum(1 for a, b, _ in ans if a == b),
           overlap_with_logged_questions=len(got & logged), units=stt["units_before"])
print(json.dumps(res))
json.dump(res, open(f"/bhallukah/dd25007/phaseD2/out/gate2_replay_{sys.argv[1] if len(sys.argv) > 1 else 'x'}.json", "w"))
