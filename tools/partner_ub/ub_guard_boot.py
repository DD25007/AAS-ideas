"""Phase UB (owner addendum 2, 25 Nov 2026): the DINOv2 guard of EVERY run of this phase, all modes (base alone, aas, nodq30, gt, SpCL).
Called first thing in the training process by tools/partner_ub/run_base.py (the six bases) and scripts/train_forkserver.py (our repo's runs) when the wrapper sets UB_DINO_GUARD=1: loads ours/nod/guard.py (opening any path containing
"dino", or phaseD3/dino_pool.npy, or constructing a model whose name contains "dinov2", raises DinoAccessError and is counted) and logs `[nod-guard] DINO_ACCESS=<n> final` at the end of the process; `round()` logs it at the end of every
question round (called from ub_common.apply_hook).  UB_GUARD_SELFTEST=1: instead of training, try to open the DINOv2 cache, expect the error, log the result and exit (G-guard)."""
import os, sys, atexit


def startup():
    if os.environ.get("UB_DINO_GUARD") != "1": return
    import pathlib, importlib.metadata, numpy   # noqa: F401  (imported BEFORE the guard patches io.open: pathlib's accessor keeps io.open as a class attribute, and a Python function there would be bound as a method (TypeError); MS0 installed the guard after torch had been imported)
    import torch, tqdm   # noqa: F401
    from ours.nod import guard
    guard.install()
    atexit.register(lambda: print(f"[nod-guard] DINO_ACCESS={guard.access_count()} final blocked={guard._S['blocked']}", flush=True))
    print("[nod-guard] installed (UB_DINO_GUARD=1)", flush=True)
    if os.environ.get("UB_GUARD_SELFTEST") == "1":
        for p in ("/bhallukah/dd25007/phaseD3/dino_pool.npy", "/some/where/dinov2_vitl14.pth"):
            try:
                open(p, "rb"); print(f"[guard-selftest] FAIL: open({p!r}) did not raise", flush=True); sys.exit(3)
            except guard.DinoAccessError as e:
                print(f"[guard-selftest] open({p!r}) raised DinoAccessError: {str(e)[:80]}", flush=True)
        try:
            import torch; torch.hub.load("facebookresearch/dinov2", "dinov2_vits14"); print("[guard-selftest] FAIL: torch.hub.load did not raise", flush=True); sys.exit(3)
        except guard.DinoAccessError: print("[guard-selftest] torch.hub.load('facebookresearch/dinov2', ...) raised DinoAccessError", flush=True)
        print(f"[guard-selftest] PASS DINO_ACCESS={guard.access_count()}", flush=True); sys.exit(0)


def round(epoch):
    if os.environ.get("UB_DINO_GUARD") == "1":
        from ours.nod import guard
        return guard.round_end(epoch)
