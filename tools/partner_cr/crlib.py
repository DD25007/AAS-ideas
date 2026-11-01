"""Phase CR library (CPU only).  Imports `infra` from THIS worktree first (so the K harness `klib` uses it), then the K harness unchanged (tools/partner_k/klib.py of this worktree;
klib itself still reads e2lib from the K worktree path, same commit babed51).  Ground truth is used only to answer questions (inside klib) and in the metrics."""
import sys, os, json, time, collections
CR = "/storage/dd25007/AAS-ideas-cr"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, CR)
import infra.merge_fuse, infra.merge_oracle                       # before klib / e2lib put another checkout on the path
sys.path.insert(0, CR + "/tools/partner_k")
import numpy as np
import klib as KL
from klib import MF, MO

OUT = "/bhallukah/dd25007/phaseCR"; os.makedirs(OUT, exist_ok=True)
STATES = KL.STATES
SEA = "SeaStarReID2023"


def cpu_seconds():
    t = os.times(); return t.user + t.system + t.children_user + t.children_system
