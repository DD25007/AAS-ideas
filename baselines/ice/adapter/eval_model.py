"""Phase UB adapter: evaluation model loader of ICE: ice.models.resnet50 (the EMA model's state dict is what the final checkpoint holds), eval mode = BN feature, L2-normalised (ice/models/resnet.py)."""
import os, sys
import torch
from torch import nn
UP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "upstream")


def load(ckpt, device):
    sys.path.insert(0, UP)
    from ice import models
    model = models.create("resnet50", pretrained=False, num_features=0, dropout=0, num_classes=0).to(device)
    model = nn.DataParallel(model)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck.get("epoch")
