"""Phase UB (owner addendum 2, 25 Nov 2026): the DINOv2 guard of EVERY run of this phase, all modes (base alone, aas, nodq30, gt, SpCL).
Called first thing in the training process by tools/partner_ub/run_base.py (the six bases) and scripts/train_forkserver.py (our repo's runs) when the wrapper sets UB_DINO_GUARD=1: loads ours/nod/guard.py (opening any path containing
"dino", or phaseD3/dino_pool.npy, or constructing a model whose name contains "dinov2", raises DinoAccessError and is counted) and logs `[nod-guard] DINO_ACCESS=<n> final` at the end of the process; `round()` logs it at the end of every
question round (called from ub_common.apply_hook).  UB_GUARD_SELFTEST=1: instead of training, try to open the DINOv2 cache, expect the error, log the result and exit (G-guard)."""
import os, sys, atexit


def startup():
    if os.environ.get("UB_DINO_GUARD") != "1": return
    import torch   # noqa: F401  FIRST, as in an unguarded run: torch's import sets MKL_THREADING_LAYER=GNU, but only when numpy has not been imported yet; importing numpy first left the variable unset and every DataLoader
                   # worker (forkserver) died with "mkl-service + Intel(R) MKL: MKL_THREADING_LAYER=INTEL is incompatible with libgomp" (3C, 25 Nov)
    import pathlib, importlib.metadata, numpy, tqdm   # noqa: F401  (imported BEFORE the guard patches io.open: pathlib's accessor keeps io.open as a class attribute, and a Python function there would be bound as a method (TypeError); MS0 installed the guard after torch had been imported)
    from ours.nod import guard
    # library-file exemption (as MS0 Part B's guard exemption): a path under the Python environment's prefix is a library file, never data (transformers lists its own model files, among them mm_grounding_dino/ and dinov2/
    # modules, when it is first imported: blocking that would make every import of wildlife_tools / spcl fail).  The model-construction hooks (torch.hub / timm / transformers names) and every path outside the prefix stay blocked.
    prefixes = tuple(os.path.join(os.path.realpath(p), "") for p in {sys.prefix, sys.base_prefix, sys.exec_prefix})
    orig = guard.is_dino
    def is_dino(x, _o=orig):
        try:
            sp = os.path.realpath(os.fspath(x)) if not isinstance(x, int) else ""
        except (TypeError, ValueError):
            sp = ""
        if isinstance(sp, bytes): sp = sp.decode(errors="replace")
        if sp and sp.startswith(prefixes): return False
        return _o(x)
    guard.is_dino = is_dino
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
