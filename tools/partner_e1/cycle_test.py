"""E1.3 extra: the train_al-side function infra/merge_fuse.cycle_step run for two consecutive merge cycles (epochs 10 and 20) on the E0 seed-0 state (CPU): history file written at
epoch 10 and read at epoch 20, scorer used from the first question of cycle 2, routing path with B_k from the formula, state files saved, cap respected."""
import sys, os, json, types, shutil
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e0")
from e0lib import *
from infra import merge_fuse as MF
st = load_state(0, with_rerank=True)
T = "/bhallukah/dd25007/phaseE1/gates/cycle_test"; shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
res = {}
for routing in ("off", "yield"):
    args = types.SimpleNamespace(logs_dir=f"{T}/{routing}/logs", merge_state_dir=f"{T}/{routing}/state", merge_queries="fuse_u", merge_routing=routing, merge_cycles="1,2,3,4", al_offset=0, eval_step=10,
                                 merge_q_per_cycle=1250, human_pair_cap=67358)
    ml, cl = list(st["ml"])[:12000], list(st["cl"])[:25000]; rer = np.asarray(st["rerank"]); out = []
    for epoch in (10, 20):
        before = (len(ml), len(cl))
        # pretend ConSam's own answers of this cycle are the last 3000 pairs (only used for s_k)
        mlcl_before = (len(ml) - 100, len(cl) - 2900)      # s_k = 0.033: routing is not stopped by yield, only by B_k
        a, s = MF.cycle_step(args, epoch, st["P"], st["feat"], ml, cl, st["gt"], st["ds"], st["ds_names"], st["species_img"], rer, st["dino"], mlcl_before)
        first = json.loads(open(f"{args.logs_dir}/merge_fuse/questions_epoch{epoch}.jsonl").readline())
        out.append(dict(epoch=epoch, asked=s["asked"], stop=s["stop_reason"], history_before=s["history_before"], first_scorer=first["scorer"], routing=s.get("routing"), q_lines=sum(1 for _ in open(f"{args.logs_dir}/merge_fuse/questions_epoch{epoch}.jsonl")),
                        files=sorted(os.listdir(f"{args.merge_state_dir}/epoch{epoch}")), consumed_plus=len(ml) + len(cl) + len(a)))
        for x, y, same in a: (ml if same else cl).append((x, y))      # the answers enter the lists, as add_answers does
    res[routing] = out
    assert out[1]["history_before"] == out[0]["asked"] and out[1]["first_scorer"] != "R_DINO", out
print(json.dumps(res, indent=1, default=str)); json.dump(res, open(f"{T}/result.json", "w"), indent=1, default=str)
