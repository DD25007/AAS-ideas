"""Phase UB adapter: evaluation model loader of 3C: CCC.models.resnet50 (GeM, BN, L2-normalised in eval mode: CCC/models/resnet.py:66-68, the feature `exact_features` / Evaluator use)."""
import os, sys
import torch
from torch import nn
UP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "upstream")


def load(ckpt, device):
    # the built copy (with the compiled extensions) is only needed for training; the model class needs neither, so the unmodified upstream package is imported
    sys.path.insert(0, UP)
    import importlib; ccc_models = importlib.import_module("CCC.models")
    model = ccc_models.create("resnet50", pretrained=None, norm=True, pooling_type="gem").to(device)
    model = nn.DataParallel(model)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck.get("epoch")
