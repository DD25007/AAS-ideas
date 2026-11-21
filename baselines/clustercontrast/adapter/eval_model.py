"""Phase UB adapter: the evaluation model loader of ClusterContrast for tools/partner_ub/eval_external.py.
Builds the base's own model class (clustercontrast.models.resnet50: ResNet-50, GeM pooling, BN, no embedding; eval mode returns the L2-normalised BN feature) and loads a final checkpoint."""
import os, sys
import torch
from torch import nn
UP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "upstream")


def load(ckpt, device):
    sys.path.insert(0, UP)
    from clustercontrast import models
    model = models.create("resnet50", pretrained=False, num_features=0, norm=True, dropout=0, num_classes=0, pooling_type="gem").to(device)
    model = nn.DataParallel(model)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck.get("epoch")
