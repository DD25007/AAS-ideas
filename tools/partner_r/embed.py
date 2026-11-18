"""Phase R: after a run finishes, with its checkpoint_50.pth.tar:
  GATE      utils.get_evaluation_results (query 7,626 / gallery 8,630) at the checkpoint must reproduce the run's logged evaluation_metrics_50.json / micro_metrics_50.json exactly;
  FEATURES  final-model features of default_query, default_gallery (DeepFeatures, the evaluation's extractor) and of the 20,565 pool images (test transform), saved to
            <out> (q, g, pool; pool rows in sorted(pool) order = tools/fragment_sim/data/pool.npz).
usage: embed.py <name> <run dir> [--device cuda:0] [--out PATH] [--ckpt PATH] [--no-gate]   (--ckpt/--no-gate: G-data's evaluation of C0 seed 0)"""
import os, sys, json, time, argparse
os.environ.setdefault("TORCH_HOME", "/storage/dd25007/cache/torch")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import numpy as np, torch
from torch import nn


class PoolDS(torch.utils.data.Dataset):          # module level: forkserver workers must be able to pickle it
    def __init__(self, paths, tf): self.paths, self.tf = paths, tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        from PIL import Image
        return self.tf(Image.open(str(self.paths[i])).convert("RGB"))


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def wait_for_vram():
    """addendum 4 (owner's updated GPU rule: re-read free memory before EVERY launch, serial jobs inside one script included): block until the physical card has >= EMBED_NEED_MIB free
    (default 18,728 = 16,680 MiB peak + 2 GiB; embed.py's own peak was never measured, so the arms' peak is used).  CUDA_VISIBLE_DEVICES holds the physical index; no CUDA call is made before this returns."""
    import subprocess
    need = int(os.environ.get("EMBED_NEED_MIB", "18728")); dev = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    if not dev.isdigit(): return
    t0 = time.time(); waited = False
    while True:
        try: free = int(subprocess.run(["nvidia-smi", "--id=" + dev, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout.strip())
        except Exception: free = need
        if free >= need: break
        if not waited: log(f"[vram-gate] card {dev}: free {free} MiB < {need}; waiting"); waited = True
        time.sleep(120)
    log(f"[vram-gate] card {dev}: free {free} MiB >= {need} after {time.time() - t0:.0f} s")


def main():
    import multiprocessing as mp; mp.set_start_method("forkserver", force=True)
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("run"); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None); ap.add_argument("--no-gate", action="store_true"); ap.add_argument("--scratch", default=None, help="where gate_eval/ and embed_gate.json go (default: the run dir; set it for a run dir of another phase)"); a = ap.parse_args()
    scratch = a.scratch or a.run
    wait_for_vram()
    from spcl import models
    from utils import get_evaluation_results
    from wildlife_tools.features import DeepFeatures
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    dataset = C.get_dataset(); dq, dg = dataset.default_query, dataset.default_gallery
    logs = f"{a.run}/logs"; ck_path = a.ckpt or f"{logs}/checkpoint_50.pth.tar"
    model = models.create("resnet50", num_features=0, norm=True, dropout=0, num_classes=0).to(a.device); model = nn.DataParallel(model)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False); model.load_state_dict(ck["state_dict"]); model.eval()
    ex = DeepFeatures(model, device=a.device, num_workers=6, batch_size=32)
    out = a.out or f"{a.run}/feats_{a.name}.npz"; os.makedirs(os.path.dirname(out), exist_ok=True)
    if not a.no_gate:
        folder = f"{scratch}/gate_eval"; os.makedirs(folder, exist_ok=True)
        get_evaluation_results(ex, dataset, folder, 49); model = model.to(a.device)
        new_e = json.load(open(f"{folder}/evaluation_metrics_50.json")); new_m = json.load(open(f"{folder}/micro_metrics_50.json"))
        ld = f"{logs}/wildlife/combined/evaluation"
        old_e = json.load(open(f"{ld}/evaluation_metrics_50.json")); old_m = json.load(open(f"{ld}/micro_metrics_50.json"))
        diffs = [abs(x - y) for k in old_e for x, y in zip(old_e[k], new_e[k])] + [abs(old_m[k] - new_m[k]) for k in old_m]
        ok = (old_e == new_e) and (old_m == new_m)
        gate = dict(ok=bool(ok), max_abs_diff=float(max(diffs)), macro_mAP_new=float(np.mean(new_e["mAP"])), macro_mAP_logged=float(np.mean(old_e["mAP"])), n_values=len(diffs))
        json.dump(gate, open(f"{scratch}/embed_gate.json", "w"), indent=1); log(a.name, "GATE", gate)
        if not ok: log("GATE FAILED"); sys.exit(2)
    pool = np.load(C.POOL, allow_pickle=True)["paths"]
    fq = np.asarray(ex(dq).features, np.float32); model = model.to(a.device); fg = np.asarray(ex(dg).features, np.float32); model = model.to(a.device)
    model.eval(); fp = []
    for x in torch.utils.data.DataLoader(PoolDS(pool, dataset.test_transform), batch_size=64, shuffle=False, num_workers=6):
        with torch.no_grad(): fp.append(model(x.to(a.device)).cpu().numpy())
    np.savez(out, q=fq, g=fg, pool=np.concatenate(fp).astype(np.float32)); log(a.name, "features saved", fq.shape, fg.shape, out, "epoch", ck.get("epoch"))


if __name__ == "__main__": main()
