"""D3.0: frozen DINOv2-large CLS features of every pool image, cached once.  Definition = D1's R_DINO (tools/partner_d1/d15_dino.py): facebook/dinov2-large from the
local HF cache (HF_HUB_OFFLINE=1, nothing downloaded), Resize((224,224)) bilinear, ImageNet normalisation, no flip, pooler_output (CLS after the final layernorm),
L2-normalised, float32.  Rows are in the TRAINING pool order: [path for path, _, _ in sorted(dataset.train)] (the order train_al.py indexes everything with).
Writes /bhallukah/dd25007/phaseD3/dino_pool.npy and dino_pool.npy.json (npy sha256, sha256 of the newline-joined path list, shape).
usage: CUDA_VISIBLE_DEVICES=<gpu> dino_cache.py [--out /bhallukah/dd25007/phaseD3/dino_pool.npy]"""
import os, sys, json, hashlib, argparse
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["HF_HOME"] = "/storage/dd25007/cache/huggingface"
sys.path.insert(0, "/storage/dd25007/AAS-ideas")
import numpy as np, torch, torch.nn.functional as F
import os.path as osp
import multiprocessing as mp
from PIL import Image
import torchvision.transforms as TT


class DS(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.t = TT.Compose([TT.Resize((224, 224)), TT.ToTensor(), TT.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.t(Image.open(self.paths[i]).convert("RGB")), i


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/bhallukah/dd25007/phaseD3/dino_pool.npy"); a = ap.parse_args()
    from spcl import datasets
    from transformers import AutoModel
    ds = datasets.create("wildlife", osp.join("/storage/dd25007/AAS-ideas/dataroot", "wildlife"), subset="combined", dataset_split_seed=0, partition_seed=102)
    paths = [f for f, _, _ in sorted(ds.train)]
    kit = list(np.load("/storage/dd25007/AAS-ideas/tools/fragment_sim/data/pool.npz")["paths"])
    assert paths == kit, "training pool order differs from the kit pool order"
    print("pool", len(paths), flush=True)
    model = AutoModel.from_pretrained("facebook/dinov2-large", local_files_only=True).eval().cuda()
    dl = torch.utils.data.DataLoader(DS(paths), batch_size=64, num_workers=6, shuffle=False)
    out = np.zeros((len(paths), model.config.hidden_size), np.float32)
    with torch.no_grad():
        for b, (x, idx) in enumerate(dl):
            h = model(pixel_values=x.cuda()).pooler_output
            out[idx.numpy()] = F.normalize(h.float(), dim=1).cpu().numpy()
            if b % 50 == 0: print("batch", b, "/", len(dl), flush=True)
    os.makedirs(osp.dirname(a.out), exist_ok=True)
    np.save(a.out, out)
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    side = {"npy_sha256": sha, "paths_sha256": hashlib.sha256("\n".join(paths).encode()).hexdigest(), "shape": list(out.shape), "model": "facebook/dinov2-large",
            "preprocess": "Resize((224,224)) bilinear, ImageNet normalisation, pooler_output, L2-normalised, float32", "code": "tools/partner_d3/dino_cache.py"}
    json.dump(side, open(a.out + ".json", "w"), indent=1)
    print("saved", out.shape, sha, flush=True)


if __name__ == "__main__":
    mp.set_start_method("forkserver", force=True); main()
