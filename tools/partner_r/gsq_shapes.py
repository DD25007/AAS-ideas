"""Phase R G-sq, shape part (CPU).  Builds the REAL train loader and the evaluation transforms of train_al.py in the run tree, flag on (sq224) and off, fetches one batch / one image and prints one JSON line:
 train_sq224 / train_default: shape of one training tensor; eval_query / eval_gallery: shape of one evaluation tensor (dataset.default_query / default_gallery transform = the evaluation's input);
 resize_equals_eval_transform: the sq224 Resize ((224,224), default interpolation) gives a bit-identical tensor to the evaluation's Resize on the same image; the transform reprs (before / after) are in the JSON."""
import os, sys, json
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import torch, argparse
import train_al as TA
from spcl.utils.data import transforms as T
from PIL import Image
d = C.get_dataset(); out = {}
train = sorted(d.train); tset = [(f, i % 50, 0) for i, (f, _, _) in enumerate(train[:512])]
args = argparse.Namespace()
def batch(h, w):
    ld = TA.get_train_loader(args, d, h, w, 8, 0, 4, 4, trainset=tset); x = ld.next()[0]; return list(x.shape)
out["train_default"] = batch(256, 128)[1:]; TA._RESIZE_KW.clear(); out["train_sq224"] = batch(224, 224)[1:]
q, g = d.default_query, d.default_gallery; out["eval_query"] = list(q[0][0].shape) if hasattr(q, "__getitem__") and isinstance(q[0], tuple) else None
out["eval_query"] = list(q[0][0].shape); out["eval_gallery"] = list(g[0][0].shape)
img = None
p = [f for f, _, _ in train][0]
for root in (getattr(d, "images_dir", None) or "", getattr(d, "dataset_dir", None) or ""):
    if os.path.exists(os.path.join(root, p)): img = Image.open(os.path.join(root, p)).convert("RGB"); break
if img is None and os.path.exists(p): img = Image.open(p).convert("RGB")
tf_train = T.Compose([T.Resize((224, 224), **TA._RESIZE_KW), T.ToTensor()]); tf_eval = d.test_transform
out["resize_equals_eval_transform"] = bool(torch.equal(T.Compose([T.Resize((224, 224), **TA._RESIZE_KW), T.ToTensor(), T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])(img), tf_eval(img)))
out["interpolation_before"] = "train / cluster-feature: T.Resize((height, width), interpolation=3) = PIL BICUBIC at 256x128"; out["interpolation_eval"] = repr(tf_eval.transforms[0]); out["interpolation_after"] = repr(T.Resize((224, 224), **TA._RESIZE_KW))
print(json.dumps(out))
