"""Phase UB: evaluate the final checkpoint of ANY base with OUR evaluation.
  1. build the base's own model class in eval mode (registry: 'spcl' = our repo's class, others = baselines/<name>/adapter/eval_model.py: load(ckpt, device) -> nn.Module returning the base's test-time feature,
     L2-normalised, as the base's own evaluator uses it);
  2. extract query (7,626), gallery (8,630) features with wildlife_tools DeepFeatures and OUR eval transform (dataset.test_transform: Resize 224x224 bilinear, ImageNet normalisation), batch 32, 6 workers
     (exactly embed.py of Phase R);
  3. call our repo's evaluation function (utils.get_evaluation_results: macro mAP over the 13 datasets, closed queries) and write evaluation_metrics_50.json / micro_metrics_50.json to <run>/eval/;
  4. save the features q, g and the 20,565 pool images (sorted(pool) order = tools/fragment_sim/data/pool.npz) to --out.
--expect-macro M --tol T (percent points) makes the run a gate: exit 2 when |macro - M| > T.
usage: eval_external.py --base spcl --ckpt PATH --run DIR --out feats.npz [--expect-macro 60.723 --tol 0.01] [--device cuda:0] [--need-mib N]"""
import os, sys, json, time, argparse, importlib
os.environ.setdefault("TORCH_HOME", os.environ.get("UB_TORCH_HOME", "/bhallukah/dd25007/phaseV/cache/torch"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import numpy as np, torch
from torch import nn

POOL = os.environ.get("UB_POOL", "/storage/dd25007/AAS-ideas/tools/fragment_sim/data/pool.npz")      # dgx-b200: re-prefixed DGX copy via UB_POOL (unset = airawat)


class PoolDS(torch.utils.data.Dataset):          # module level: forkserver workers must be able to pickle it
    def __init__(self, paths, tf): self.paths, self.tf = paths, tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        from PIL import Image
        return self.tf(Image.open(str(self.paths[i])).convert("RGB"))


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def wait_for_vram(need):
    """no CUDA call before this returns: block until the physical card has >= need free (owner's rule, re-read before every GPU process)"""
    import subprocess
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    if not dev.isdigit(): return
    t0 = time.time(); waited = False
    while True:
        try: free = int(subprocess.run(["nvidia-smi", "--id=" + dev, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout.strip())
        except Exception: free = need
        if free >= need: break
        if not waited: log(f"[vram-gate] card {dev}: free {free} MiB < {need}; waiting"); waited = True
        time.sleep(120)
    log(f"[vram-gate] card {dev}: free {free} MiB >= {need} after {time.time() - t0:.0f} s")


def load_model(base, ckpt, device):
    if base == "spcl":
        from spcl import models
        model = models.create("resnet50", num_features=0, norm=True, dropout=0, num_classes=0).to(device); model = nn.DataParallel(model)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False); model.load_state_dict(ck["state_dict"]); model.eval(); return model, ck.get("epoch")
    sys.path.insert(0, f"{ROOT}/baselines/{base}/adapter")
    m = importlib.import_module("eval_model")
    return m.load(ckpt, device)


def main():
    import multiprocessing as mp; mp.set_start_method(os.environ.get("UB_MP_START", "forkserver"), force=True)  # dgx-b200: UB_MP_START=fork on the DGX (forkserver DataLoader workers fail there); unset = forkserver as before
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--expect-macro", type=float, default=None); ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--need-mib", type=int, default=18728); ap.add_argument("--epoch-index", type=int, default=49, help="the evaluation file index: <epoch>+1 in the file name (49 -> *_50.json)")
    a = ap.parse_args()
    wait_for_vram(a.need_mib)
    from utils import get_evaluation_results
    from wildlife_tools.features import DeepFeatures
    import wr10k_split as W
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    dataset = W.load_ours(); dq, dg = dataset.default_query, dataset.default_gallery
    model, ep = load_model(a.base, a.ckpt, a.device); model.eval()
    ex = DeepFeatures(model, device=a.device, num_workers=6, batch_size=32)
    folder = f"{a.run}/eval"; os.makedirs(folder, exist_ok=True)
    get_evaluation_results(ex, dataset, folder, a.epoch_index); model = model.to(a.device)
    e = json.load(open(f"{folder}/evaluation_metrics_{a.epoch_index + 1}.json")); m = json.load(open(f"{folder}/micro_metrics_{a.epoch_index + 1}.json"))
    macro = float(np.mean(e["mAP"])) * 100
    res = dict(base=a.base, ckpt=a.ckpt, ckpt_epoch=ep, macro_mAP=macro, n_datasets=len(e["mAP"]), micro=m)
    if a.expect_macro is not None:
        res["expect_macro"] = a.expect_macro; res["abs_diff_pp"] = abs(macro - a.expect_macro); res["gate_pass"] = bool(res["abs_diff_pp"] <= a.tol)
    json.dump(res, open(f"{a.run}/eval_external.json", "w"), indent=1); log("EVAL", json.dumps(res))
    pool = np.load(POOL, allow_pickle=True)["paths"]
    fq = np.asarray(ex(dq).features, np.float32); model = model.to(a.device); fg = np.asarray(ex(dg).features, np.float32); model = model.to(a.device)
    model.eval(); fp = []
    for x in torch.utils.data.DataLoader(PoolDS(pool, dataset.test_transform), batch_size=64, shuffle=False, num_workers=6):
        with torch.no_grad(): fp.append(model(x.to(a.device)).cpu().numpy())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, q=fq, g=fg, pool=np.concatenate(fp).astype(np.float32)); log("features saved", fq.shape, fg.shape, a.out)
    if a.expect_macro is not None and not res["gate_pass"]: log("GATE FAILED"); sys.exit(2)


if __name__ == "__main__": main()
