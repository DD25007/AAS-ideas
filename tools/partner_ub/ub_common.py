"""Phase UB: the code the patched upstream scripts import (put the tree root and tools/partner_ub on PYTHONPATH).

  wr10k()                     the WR10k split as the six bases' dataset protocol (train = pool sorted by path, pid -1, camera 0; query / gallery with integer pids), from OUR split code (wr10k_split.py)
  add_args(parser)            --train-input sq224, --ub-hook {off,aas,nodq30,gt}, --ub-hook-flags, --ub-run-dir, --ub-resume, --ub-eps
  resize_kw(args, h, w)       -> the Resize used for training / clustering: default bicubic at (h, w); sq224 = torchvision's default bilinear at 224x224 (train_al.py:85-87,228-231)
  make_hook(args, epochs)     the AL hook of al_hook/ for this run
  apply_hook(...)             the one call at the point where the base turns clustering output into pseudo-labels; saves the labels of every epoch
  save_resume / load_resume   default-off per-epoch full-state resume (model(s), optimiser, scheduler, base extras, RNG states, epoch, hook state); resume files at the question cycles are kept
  log_gpu / seed helpers
Nothing here changes a base's behaviour unless its flag is given."""
import os, sys, json, time, random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path: sys.path.insert(0, p)


# ------------------------------------------------------------------ data
class WR10k:
    """dataset object in the protocol of the six bases: .train / .query / .gallery = lists of (path, pid, camid), .images_dir"""
    images_dir = ""
    def __init__(self, verbose=True):
        import wr10k_split as W
        ds = W.load_ours(); L = W.lists(ds)
        ids = {p: i for i, p in enumerate(sorted({e[1] for e in L["query"]} | {e[1] for e in L["gallery"]}))}
        self.train = sorted((e[0], -1, 0) for e in L["pool"])          # no ground-truth identity in the training object; sorted(pool) = the row order of our repo, DINO cache, species cache
        self.query = [(e[0], ids[e[1]], 0) for e in L["query"]]
        self.gallery = [(e[0], ids[e[1]], 0) for e in L["gallery"]]
        self.dataset_dir = L["images_dir"]; self.num_train_pids = 1; self.num_train_imgs = len(self.train); self.num_train_cams = 1
        self.num_query_pids = len(set(e[1] for e in self.query)); self.num_query_imgs = len(self.query); self.num_query_cams = 1
        self.num_gallery_pids = len(set(e[1] for e in self.gallery)); self.num_gallery_imgs = len(self.gallery); self.num_gallery_cams = 1
        if verbose: print(f"=> WR10k (adapter): pool {len(self.train)} query {len(self.query)} gallery {len(self.gallery)}, camera id 0 for every image", flush=True)


def wr10k(): return WR10k()


# ------------------------------------------------------------------ args
def add_args(parser):
    g = parser.add_argument_group("Phase UB")
    g.add_argument("--train-input", type=str, default=None, choices=["sq224"], help="sq224: train and cluster at 224x224 with the evaluation's resize (default: the base's own)")
    g.add_argument("--ub-hook", type=str, default="off", choices=["off", "aas", "nodq30", "gt", "aas_frozen"])
    g.add_argument("--ub-hook-flags", type=str, default="", help="extra train_al.py-style flags for the hook (merge / cap flags of Q30), one string")
    g.add_argument("--ub-run-dir", type=str, default=None, help="run directory: labels/, questions via the hook's logs_dir, resume/")
    g.add_argument("--ub-resume", type=str, default=None, help="resume file (or 'latest' = <run>/resume/resume_latest.pth when it exists)")
    g.add_argument("--ub-eps", type=float, default=None, help="the base's DBSCAN eps handed to the hook (default: the base's own --eps)")
    g.add_argument("--ub-constraints", type=str, default=None, help="aas_frozen (PurificationReID student): the teacher's final ML/CL constraints file (written by the aas / q30 hook at the end of training)")
    g.add_argument("--ub-k", type=str, default="labelfree", choices=["labelfree", "oracle"], help="3C only: the number of clusters HDC is asked for. labelfree = number of DBSCAN clusters (eps 0.6, min_samples 4) on the Jaccard-re-ranked distance of the epoch; oracle = the true K of the pool (1,488; uses label information; descriptive arm only)")
    g.add_argument("--ub-loss-trace", type=int, default=0, help="G-hook-off: record the first N training losses (every scalar .backward() of epoch 0) to <run>/loss_trace.json (default off)")
    g.add_argument("--ub-exit-after-epoch", type=int, default=None, help="smoke: exit with code 3 (a simulated crash) at the end of this epoch, after the resume file is written; the wrapper then restarts from it")
    g.add_argument("--ub-cycle-epochs", type=str, default=None, help="smoke only: AL cycle epochs of the hook as a comma list (default round(k E/5))")
    return parser


def resize_kw(args):
    """kwargs of T.Resize((h, w), ...) for training and the clustering feature loader"""
    return {} if getattr(args, "train_input", None) == "sq224" else {"interpolation": 3}


def input_hw(args, h, w):
    return (224, 224) if getattr(args, "train_input", None) == "sq224" else (h, w)


# ------------------------------------------------------------------ hook
def _install_loss_trace(args):
    """records float(loss) of the first N one-element backward() calls (reads the value only; no change to any computation)"""
    import torch
    n = args.ub_loss_trace; rec = []; orig = torch.Tensor.backward; path = f"{args.ub_run_dir}/loss_trace.json"; calls = {"n": 0, "dims": {}}
    def bw(self, *a, **k):
        calls["n"] += 1; _k = f"{self.dim()}:{self.numel()}"; calls["dims"][_k] = calls["dims"].get(_k, 0) + 1
        if len(rec) < n and self.numel() == 1:      # a scalar or a one-element tensor (ICE's loss has shape (1,): found 22 Nov, its first G-hook-off traces were empty)
            rec.append(float(self.detach().cpu()))
            if len(rec) == n: json.dump(rec, open(path, "w"))
        return orig(self, *a, **k)
    torch.Tensor.backward = bw
    import atexit
    def dump():                      # a run that ends before N scalar backward() calls still leaves what it recorded + the call counts (diagnosis); loss_trace.json itself is only written when N were recorded
        try: json.dump(dict(recorded=len(rec), wanted=n, backward_calls=calls["n"], by_dim=calls["dims"], losses=rec), open(f"{args.ub_run_dir}/loss_trace_diag.json", "w"))
        except Exception: pass
    atexit.register(dump)


def make_hook(args, epochs, eps, rerank_k1=30, rerank_k2=6):
    from al_hook import make_hook as mk
    if getattr(args, "ub_loss_trace", 0): _install_loss_trace(args)
    mode = args.ub_hook
    if mode in ("off", "gt"): return mk(mode)
    if mode == "aas_frozen":
        return mk(mode, eps=(args.ub_eps if args.ub_eps is not None else eps), epochs=epochs, logs_dir=f"{args.ub_run_dir}/logs_hook", k1=rerank_k1, k2=rerank_k2, constraints=args.ub_constraints)
    run = args.ub_run_dir; flags = args.ub_hook_flags.split() if args.ub_hook_flags else []
    es = None
    if getattr(args, "ub_cycle_epochs", None):          # smoke only: cycles at the listed epochs (a uniform step), e.g. "0,1" -> eval_step 1
        ce = [int(x) for x in args.ub_cycle_epochs.split(",")]; es = ce[1] - ce[0] if len(ce) > 1 else 1; assert ce[0] == 0
    return mk(mode, eps=(args.ub_eps if args.ub_eps is not None else eps), epochs=epochs, logs_dir=f"{run}/logs_hook", k1=rerank_k1, k2=rerank_k2, extra_flags=flags, eval_step=es)


def sq(labels):
    """labels with -1 -> unique singleton ids (the convention of our label-quality tools, train_al.py:635-648)"""
    from al_hook.aas import unique_singletons
    return unique_singletons(labels)


def apply_hook(hook, args, epoch, features, labels, rerank_dist=None):
    """features: torch tensor or numpy (N, D) in sorted(pool) order; labels: base's output (-1 = un-clustered); returns the labels the base trains on.  Saves labels/epoch{e}_*.npy."""
    labels = np.asarray(labels); d = f"{args.ub_run_dir}/labels"; os.makedirs(d, exist_ok=True)
    if os.environ.get("UB_GUARD_HOOKTEST") == "1":          # G-guard (addendum 2): a deliberate attempt to open the DINOv2 cache INSIDE the hook of a real base run; the guard must raise
        import ours.nod.guard as _g
        try: open("/bhallukah/dd25007/phaseD3/dino_pool.npy", "rb"); print("[guard-hooktest] FAIL: the DINOv2 cache was opened inside the hook", flush=True); sys.exit(3)
        except _g.DinoAccessError as e: print(f"[guard-hooktest] PASS: DinoAccessError raised inside the hook at epoch {epoch} (base {args.ub_hook}, {len(labels)} labels): {str(e)[:70]}; DINO_ACCESS={_g.access_count()}", flush=True); sys.exit(0)
    out = hook(epoch, features, labels, rerank_dist)
    out = np.asarray(out)
    np.save(f"{d}/epoch{epoch}_labels_in.npy", labels.astype(np.int32)); np.save(f"{d}/epoch{epoch}_labels_base.npy", out.astype(np.int32)); np.save(f"{d}/epoch{epoch}_labels_post.npy", sq(out).astype(np.int32))
    n_cl = len(set(out.tolist()) - {-1}); n_un = int((out == -1).sum())
    print(f"[ub-labels] epoch {epoch}: mode {args.ub_hook}: {n_cl} clusters, {n_un} un-clustered, {len(out) - n_un} images trained on", flush=True)
    if args.ub_hook != "off":
        import ub_guard_boot; ub_guard_boot.round(epoch)          # addendum 2: DINO_ACCESS is logged at the end of every question round
    return out


def hdc_k(args, epoch, rerank_dist):
    """3C: K for this epoch's HDC (patches/04_hook).  labelfree: reads ONLY the re-ranked distance matrix of the epoch (no label of any kind): K = number of clusters (noise excluded) of DBSCAN(eps 0.6,
    min_samples 4, precomputed).  oracle: the true number of pool identities (reads the ground truth; the 'oracle-K' arm, descriptive, outside every reading).  K is logged per epoch."""
    if args.ub_k == "oracle":
        import wr10k_split as W
        ds = W.load_ours(); K = len(set(pid for _, pid, _ in ds.train))
    else:
        from sklearn.cluster import DBSCAN
        ids = DBSCAN(eps=0.6, min_samples=4, metric="precomputed", n_jobs=-1).fit_predict(np.asarray(rerank_dist))
        K = len(set(ids.tolist()) - {-1})
    assert K >= 2, f"K estimate {K}"
    print(f"[3c-K] epoch {epoch}: K={K} ({args.ub_k})", flush=True)
    if args.ub_run_dir:
        f = f"{args.ub_run_dir}/K_per_epoch.json"; d = json.load(open(f)) if os.path.exists(f) else {}; d[str(epoch)] = dict(K=int(K), rule=args.ub_k); json.dump(d, open(f, "w"))
    return int(K)


def finish_hook(hook, args):
    """end of training: the hook writes its final constraints (the PurificationReID student reads them) and closes its record"""
    if hook is None: return
    hook.finish()
    if hasattr(hook, "write_constraints"): hook.write_constraints(f"{args.ub_run_dir}/constraints.json")


# ------------------------------------------------------------------ resume
def _rng():
    import torch
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(), cuda=(torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))


def _set_rng(s):
    import torch
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None: torch.cuda.set_rng_state_all(s["cuda"])


def cycle_epochs(epochs): return [int(round(k * epochs / 5)) for k in range(5)]


def save_resume(args, epoch, epochs, objs, hook=None, extra=None):
    """objs: dict name -> object with state_dict() (models, optimisers, schedulers); extra: picklable dict of the base's own state (memory banks, labels...).  Written after the epoch is completely finished."""
    if not args.ub_run_dir: return
    import torch
    rd = f"{args.ub_run_dir}/resume"; os.makedirs(rd, exist_ok=True)
    st = dict(format="aas-ideas/ub-resume/v1", epoch=int(epoch), epochs=int(epochs), objs={k: v.state_dict() for k, v in objs.items()}, extra=extra or {}, rng=_rng(),
              hook=(hook.state_dict() if hook is not None else {}), key=dict(train_input=args.train_input, ub_hook=args.ub_hook, ub_hook_flags=args.ub_hook_flags, epochs=epochs))
    tmp = f"{rd}/resume_latest.pth.tmp"; torch.save(st, tmp); os.replace(tmp, f"{rd}/resume_latest.pth")
    if (epoch in cycle_epochs(epochs)[1:]):
        import shutil; shutil.copyfile(f"{rd}/resume_latest.pth", f"{rd}/resume_epoch{epoch}.pth")
    print(f"[ub-resume] wrote {rd}/resume_latest.pth (end of epoch {epoch})", flush=True)
    if args.ub_exit_after_epoch is not None and epoch == args.ub_exit_after_epoch: print("[ub-resume] --ub-exit-after-epoch reached: simulated crash (exit 3)", flush=True); sys.exit(3)


def load_resume(args, epochs, objs, hook=None):
    """-> (start_epoch, extra) ; (0, None) when no resume is asked or no file exists"""
    path = args.ub_resume
    if not path: return 0, None
    if path == "latest": path = f"{args.ub_run_dir}/resume/resume_latest.pth"
    if not os.path.exists(path): return 0, None
    import torch
    st = torch.load(path, map_location="cpu", weights_only=False)
    assert st["format"] == "aas-ideas/ub-resume/v1"
    key = dict(train_input=args.train_input, ub_hook=args.ub_hook, ub_hook_flags=args.ub_hook_flags, epochs=epochs)
    if st["key"] != key: raise RuntimeError(f"--ub-resume refused: configuration differs from the saved run: {st['key']} vs {key}")
    for k, v in objs.items(): v.load_state_dict(st["objs"][k])
    if hook is not None and st["hook"]: hook.load_state_dict(st["hook"])
    _set_rng(st["rng"]); print(f"[ub-resume] loaded {path}: resuming at epoch {st['epoch'] + 1}", flush=True)
    return st["epoch"] + 1, st["extra"]
