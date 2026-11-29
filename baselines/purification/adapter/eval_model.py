"""Phase UB adapter: evaluation model loader of PurificationReID: Purification.models.resnet50 (GeM, BN; in eval mode it returns (global, upper, lower) L2-normalised BN features).  Purification's own
evaluator (Purification/evaluators.py:173-176) tests with the GLOBAL feature only, so the model is wrapped to return it (the up / down features are used only for the clustering distance)."""
import os, sys
import torch
from torch import nn
UP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "upstream")


class GlobalOnly(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        o = self.m(x)
        return o[0] if isinstance(o, (tuple, list)) else o


def load(ckpt, device):
    sys.path.insert(0, UP)
    os.environ.setdefault("TORCH_HOME", "/bhallukah/dd25007/phaseV/cache/torch")
    from Purification import models
    # the unpatched upstream model file loads ./pretrained/resnet50-19c8e357.pth (cwd-relative) at construction; the checkpoint overwrites every weight, so give it the same ImageNet tensors from the
    # torchvision cache (what patch 01 does for training) for the duration of the constructor
    _tl = torch.load
    def _load(f, *a, **k):
        if isinstance(f, str) and f.endswith("resnet50-19c8e357.pth"): f = os.path.join(os.environ["TORCH_HOME"], "hub/checkpoints/resnet50-0676ba61.pth")
        return _tl(f, *a, **k)
    torch.load = _load
    try: model = models.create("resnet50", pretrained=False, num_features=0, norm=True, dropout=0, num_classes=0, pooling_type="gem")
    finally: torch.load = _tl
    model = nn.DataParallel(model)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); model.load_state_dict(ck["state_dict"]); model = nn.DataParallel(GlobalOnly(model.module)).to(device); model.eval()
    return model, ck.get("epoch")
