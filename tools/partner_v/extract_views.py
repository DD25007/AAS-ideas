"""Phase V1 part A: frozen image features of the 20,565 pool images for one view, with memory / time / parameter bookkeeping (A0).
  --view dino : facebook/dinov2-large CLS (pooler_output), Resize 224x224 bilinear, ImageNet norm, L2   (definition of tools/partner_d3/dino_cache.py)
  --view a    : the repo's re-ID ResNet-50 at its initialisation: spcl.models.resnet50(pretrained=True) = torchvision IMAGENET1K_V1 (spcl/models/resnet.py:40), layer4 stride 1, GAP, feat_bn (init), L2; test transform 256x128 bicubic
  --view a2   : the same architecture with torchvision IMAGENET1K_V2 backbone weights
  --view b    : torchreid osnet_x1_0 with osnet_x1_0_imagenet.pth (ImageNet weights), 512-d pooled feature, L2; 256x128 bilinear
Rows in the training pool order (checked against the D3 cache's path sha).  Writes <out>/<view>.npy (+ .json with sha256, params, peak GPU memory, times).
usage: CUDA_VISIBLE_DEVICES=<g> extract_views.py --view dino [--limit N] [--out /bhallukah/dd25007/phaseV/views] [--bs 64]"""
import os, sys, json, time, hashlib, argparse, threading, subprocess
os.environ.setdefault("HF_HUB_OFFLINE", "1")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
import numpy as np, torch, torch.nn.functional as F
import multiprocessing as mp
from PIL import Image
import torchvision.transforms as TT

POOL = os.path.join(REPO, "tools/fragment_sim/data/pool.npz")
DINO_SIDE = "/bhallukah/dd25007/phaseD3/dino_pool.npy.json"
NORM = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class DS(torch.utils.data.Dataset):
    def __init__(self, paths, tf): self.paths, self.tf = paths, tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(Image.open(self.paths[i]).convert("RGB")), i


def build(view):
    """-> (module in eval mode returning L2-normalised features, transform, description)"""
    if view in ("dino", "dinos", "dinob"):
        from transformers import AutoModel
        rid = {"dino": "facebook/dinov2-large", "dinos": "facebook/dinov2-small", "dinob": "facebook/dinov2-base"}[view]
        m = AutoModel.from_pretrained(rid, local_files_only=True).eval()
        class W(torch.nn.Module):
            def __init__(s, m): super().__init__(); s.m = m
            def forward(s, x): return F.normalize(s.m(pixel_values=x).pooler_output.float(), dim=1)
        return W(m), TT.Compose([TT.Resize((224, 224)), TT.ToTensor(), TT.Normalize(**NORM)]), rid + " CLS pooler_output, 224x224 bilinear"
    if view == "in224":      # measurement / consistency run for the idea-2 cache `in.npy`: torchvision resnet50 IMAGENET1K_V1 @224 (bicubic via the repo's test transform), GAP 2048-d, L2
        import torchvision
        import spcl.utils.data.transforms as T
        net = torchvision.models.resnet50(weights="IMAGENET1K_V1"); net.fc = torch.nn.Identity(); net.eval()
        class W(torch.nn.Module):
            def __init__(s, m): super().__init__(); s.m = m
            def forward(s, x): return F.normalize(s.m(x).float(), dim=1)
        return W(net), TT.Compose([T.Resize((224, 224), interpolation=3), TT.ToTensor(), TT.Normalize(**NORM)]), "torchvision resnet50 IMAGENET1K_V1 @224 bicubic, GAP 2048-d, L2 (idea-2 `in` definition)"
    if view in ("a", "a2"):
        from spcl.models import resnet as R
        import spcl.utils.data.transforms as T
        net = R.resnet50(pretrained=True, num_features=0, norm=True, dropout=0, num_classes=0)       # exactly create_model's call (train_al.py:183), weights IMAGENET1K_V1
        if view == "a2":
            import torchvision
            v2 = torchvision.models.resnet50(weights="IMAGENET1K_V2")
            v2.layer4[0].conv2.stride = (1, 1); v2.layer4[0].downsample[0].stride = (1, 1)
            seq = torch.nn.Sequential(v2.conv1, v2.bn1, v2.relu, v2.maxpool, v2.layer1, v2.layer2, v2.layer3, v2.layer4)
            net.base.load_state_dict(seq.state_dict())
        net.eval()
        return net, TT.Compose([T.Resize((256, 128), interpolation=3), TT.ToTensor(), TT.Normalize(**NORM)]), \
            ("torchvision IMAGENET1K_V1" if view == "a" else "torchvision IMAGENET1K_V2") + " ResNet-50, layer4 stride 1, GAP, feat_bn at init, L2; 256x128 bicubic"
    if view == "b":
        sys.path.insert(0, "/bhallukah/dd25007/phaseV/cache/osnet")
        import osnet
        net = osnet.osnet_x1_0(num_classes=1000, pretrained=False)
        sd = torch.load("/bhallukah/dd25007/phaseV/cache/osnet/osnet_x1_0_imagenet.pth", map_location="cpu")
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        ms = net.state_dict(); keep = {k: v for k, v in sd.items() if k in ms and v.shape == ms[k].shape}
        info = dict(loaded=len(keep), checkpoint_keys=len(sd), model_keys=len(ms), skipped=sorted(k for k in sd if k not in keep))
        net.load_state_dict({**ms, **keep}); net.eval()
        class W(torch.nn.Module):
            def __init__(s, m): super().__init__(); s.m = m
            def forward(s, x): return F.normalize(s.m(x).float(), dim=1)
        w = W(net); w.load_info = info
        return w, TT.Compose([TT.Resize((256, 128)), TT.ToTensor(), TT.Normalize(**NORM)]), "torchreid osnet_x1_0 + osnet_x1_0_imagenet.pth, 512-d, 256x128 bilinear; " + json.dumps(info)
    raise ValueError(view)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--view", required=True); ap.add_argument("--out", default="/bhallukah/dd25007/phaseV/views")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--bs", type=int, default=64); a = ap.parse_args()
    paths = [str(p) for p in np.load(POOL, allow_pickle=True)["paths"]]
    psha = hashlib.sha256("\n".join(paths).encode()).hexdigest(); assert psha == json.load(open(DINO_SIDE))["paths_sha256"], "pool order differs from the D3 cache"
    if a.limit: paths = paths[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    net, tf, desc = build(a.view); net = net.cuda()
    nparams = sum(p.numel() for p in net.parameters()); print(a.view, desc, "params", nparams, flush=True)
    dl = torch.utils.data.DataLoader(DS(paths, tf), batch_size=a.bs, num_workers=6, shuffle=False, multiprocessing_context="forkserver")
    torch.cuda.reset_peak_memory_stats(); smi = []; stop = threading.Event()
    def watch():
        pid = os.getpid()
        while not stop.is_set():
            o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            for l in o.splitlines():
                p, m = [x.strip() for x in l.split(",")]
                if int(p) == pid: smi.append(int(m))
            time.sleep(0.5)
    th = threading.Thread(target=watch, daemon=True); th.start()
    out = None; t0 = time.time(); x0 = None
    with torch.no_grad():
        for b, (x, idx) in enumerate(dl):
            if x0 is None: x0 = x.cuda()
            f = net(x.cuda()).float().cpu().numpy()
            if out is None: out = np.zeros((len(paths), f.shape[1]), np.float32)
            out[idx.numpy()] = f
            if b % 50 == 0: print("batch", b, "/", len(dl), round(time.time() - t0, 1), "s", flush=True)
    torch.cuda.synchronize(); wall = time.time() - t0
    with torch.no_grad():                                                           # GPU-only forward time on one cached batch
        for _ in range(5): net(x0)
        torch.cuda.synchronize(); t1 = time.time()
        for _ in range(30): net(x0)
        torch.cuda.synchronize(); fwd = (time.time() - t1) / 30
    stop.set(); th.join(timeout=2)
    assert np.isfinite(out).all() and (np.abs(np.linalg.norm(out, axis=1) - 1) < 1e-3).all()
    fn = f"{a.out}/{a.view}{'_limit%d' % a.limit if a.limit else ''}.npy"; np.save(fn, out)
    side = dict(view=a.view, description=desc, shape=list(out.shape), npy_sha256=hashlib.sha256(open(fn, "rb").read()).hexdigest(), paths_sha256=psha if not a.limit else None,
                params=nparams, batch_size=a.bs, torch_max_memory_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, torch_max_memory_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                nvidia_smi_process_peak_mib=max(smi) if smi else None, nvidia_smi_samples=len(smi), wall_s=wall, images_per_s=len(paths) / wall, gpu_forward_ms_per_batch=fwd * 1000, gpu_forward_images_per_s=a.bs / fwd,
                cache_bytes=os.path.getsize(fn), gpu=torch.cuda.get_device_name(0), torch=torch.__version__, hostname=os.uname().nodename, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    json.dump(side, open(fn + ".json", "w"), indent=1); print(json.dumps(side, indent=1), flush=True)


if __name__ == "__main__":
    mp.set_start_method("forkserver", force=True); main()
