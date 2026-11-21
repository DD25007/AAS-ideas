"""Phase UB adapter: evaluation model loader of RTMem: RTMem.models.resnet50 (GeM, BN, L2 in eval mode, `RTMem/models/resnet.py:73-91`)."""
import os, sys
import torch
from torch import nn
UP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "upstream")


def load(ckpt, device):
    sys.path.insert(0, UP)
    from RTMem import models
    model = models.create("resnet50", pretrained=False, num_features=0, norm=True, dropout=0, num_classes=0, pooling_type="gem").to(device)
    model = nn.DataParallel(model)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck.get("epoch")
