"""Phase UB adapter: evaluation model loader of PPLR: pplr.models.resnet50part (3 parts, classifier over up to 3,000 clusters); in eval mode it returns the global BNneck feature, L2-normalised
(pplr/models/resnet_part.py:75), which is PPLR's test-time feature."""
import os, sys
import torch
from torch import nn
UP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "upstream")


def load(ckpt, device):
    sys.path.insert(0, UP)
    from pplr.models import resnet50part
    model = resnet50part(num_parts=3, num_classes=3000, pretrained=False).to(device)
    model = nn.DataParallel(model)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck.get("epoch")
