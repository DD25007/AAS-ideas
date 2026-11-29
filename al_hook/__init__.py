"""al_hook: the one call a base makes where it turns clustering output into pseudo-labels (Phase UB).

    hook = al_hook.make_hook(mode, **cfg)           # mode: off | aas | nodq30 | gt | aas_frozen (constraints of an earlier stage, no questions)
    labels = hook(epoch, features, labels, rerank_dist=None)

features   (N, D) the features the base clusters on, rows in sorted(pool) order (the adapters present the pool already sorted)
labels     (N,) the base's own clustering output, -1 = un-clustered
rerank_dist (N, N) the distance the base clustered on (numpy), needed by aas / nodq30
returns    (N,) labels for the base's training: contiguous 0..K-1, -1 = un-clustered (size-1 clusters), as the base expects.
Every mode is a thin wrapper around our repository's own code (see README.md); nothing is copied.
"""
from .off import OffHook
from .gt import GTHook


def make_hook(mode, **cfg):
    if mode in (None, "off"): return OffHook(**cfg)
    if mode == "gt": return GTHook(**cfg)
    if mode == "aas":
        from .aas import AASHook; return AASHook(**cfg)
    if mode == "aas_frozen":
        from .aas import AASFrozenHook; return AASFrozenHook(**cfg)
    if mode == "nodq30":
        from .nodq30 import NODQ30Hook; return NODQ30Hook(**cfg)
    raise ValueError(f"unknown hook mode {mode!r}")
