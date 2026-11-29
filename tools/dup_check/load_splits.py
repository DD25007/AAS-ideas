import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["PYTHONHASHSEED"] = "0"
sys.path.insert(0, "/storage/dd25007/AAS-ideas")
import numpy as np
import train_al
ds = train_al.get_data("wildlife", "/storage/dd25007/AAS-ideas/dataroot", subset="combined", split_seed=0)
out = {k: [(p, int(pid) if not isinstance(pid, str) else pid) for p, pid, _ in getattr(ds, k)] for k in ("train", "gallery", "query")}
json.dump(out, open("/bhallukah/dd25007/dupcheck/splits.json", "w"))
print({k: len(v) for k, v in out.items()})
