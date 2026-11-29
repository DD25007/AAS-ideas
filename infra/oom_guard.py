"""OOM guard for runs on cards shared with other jobs (Phase D3: many runs died with CUDA / faiss out-of-memory because other users filled the card).  Pure resource handling, no
effect on any number: both parts are env-gated and a no-op unless the variable is set.

  OOM_GUARD_BALLAST_GB=<g>   at the start of main_worker, WAIT (retrying every 20 s, logging every 5 min) until the card can give this process <g> GiB, allocate them as one
                             tensor and free it again WITHOUT emptying torch's cache: the freed block stays reserved by this process and serves all of its later torch
                             allocations (training, evaluation), so they no longer compete with other jobs for the driver's free memory.
  OOM_GUARD_FORCE_FIRST=1    test hook (needs OOM_GUARD=1): the FIRST re-ranking call is run to completion, its result thrown away, and an out-of-memory error raised, so
                             the retry path runs once (Phase D4.1: a run with a forced retry must equal one without).
  OOM_GUARD=1                the re-ranking call (faiss brute-force kNN + Jaccard, pure function of the features) is retried after an out-of-memory error: torch's cache
                             (the ballast included) is released so that faiss can allocate its temporary memory, the call is repeated every 20 s until it succeeds, and the
                             ballast is taken again afterwards (best effort).  The result of a successful call is the same as without the guard.
Use: env var in the launcher (tools/partner_d3/relaunch_failed.sh)."""
import os
import sys
import time

import torch


def _gb():
    v = os.environ.get("OOM_GUARD_BALLAST_GB", "")
    return float(v) if v else 0.0


def _log(*a):
    print("[oom-guard]", *a, flush=True)


def _take_ballast(wait):
    gb = _gb()
    if gb <= 0:
        return True
    n = int(gb * 2**30)
    t0, last = time.time(), 0
    while True:
        try:
            x = torch.empty(n, dtype=torch.uint8, device="cuda")
            del x                                    # stays in torch's cache (no empty_cache)
            return True
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower():
                raise
            if not wait:
                return False
            if time.time() - last > 300:
                _log(f"waiting for {gb:g} GiB on the card ({time.time() - t0:.0f} s so far)")
                last = time.time()
            time.sleep(20)


def startup():
    if _gb() > 0:
        t0 = time.time()
        _take_ballast(wait=True)
        _log(f"ballast of {_gb():g} GiB reserved after {time.time() - t0:.0f} s; reserved now {torch.cuda.memory_reserved() / 2**30:.1f} GiB")


def _is_oom(e):
    s = str(e).lower()
    return "out of memory" in s or "allocmemory" in s or "cublas_status_alloc_failed" in s or "initializefordevice" in s


def wrap(fn):
    """re-ranking function wrapper (identity unless OOM_GUARD=1)"""
    if os.environ.get("OOM_GUARD", "") != "1":
        return fn

    force = [os.environ.get("OOM_GUARD_FORCE_FIRST", "") == "1"]

    def guarded(*a, **k):
        tries = 0
        while True:
            try:
                out = fn(*a, **k)
                if force[0]:
                    force[0] = False
                    _log("OOM_GUARD_FORCE_FIRST: discarding the first result and raising a forced out-of-memory error")
                    raise torch.OutOfMemoryError("forced out of memory (OOM_GUARD_FORCE_FIRST)")
                if tries:
                    _take_ballast(wait=False)
                return out
            except (torch.OutOfMemoryError, RuntimeError) as e:
                if not _is_oom(e):
                    raise
                tries += 1
                if tries == 1 or tries % 15 == 0:
                    _log(f"out of memory in the re-ranking call (try {tries}): releasing torch's cache and retrying in 20 s")
                torch.cuda.empty_cache()
                time.sleep(20)
    return guarded
