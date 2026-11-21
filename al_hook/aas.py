"""mode `aas`: AAS exactly as in our C0 path (train_al.py:455-500 and :745-760), on the clustering of ANOTHER base.

What is called (nothing is copied):
  spcl.sampling.consistency.ConsistencySampling.select   FINCH second view, the inconsistency graph = uncertain regions, ConSam pairs, answers from the answer key (set_gt_labels)
  spcl.utils.constrained_clustering.constrained_clustering   NP3 ("~DBSCAN") with ALL accumulated ML/CL pairs, at every epoch
  infra.merge_oracle.limit_budget / cut_last                 the budget rule (--human-pair-cap), only when the cap flags are given (Q30)
  spcl.utils.run_record.RunRecord                            the same `[record]` lines and run_record.json as train_al
The base's own clustering is the first view: ConSam's DBSCAN call (`DBSCAN(eps, min_samples=4, metric="precomputed").fit_predict(rerank_dist)`, spcl/sampling/consistency.py) is answered with the
labels the base produced (`_FirstView`, installed only for the duration of the call), so the uncertain regions are computed against the base's own clustering, whatever clusterer made it (DBSCAN, HDC).
Everything else is the repository's own: the argparse defaults (`al_hook/_args.py`), the sampler budget (`set_gt_labels`: 0.02 % of all pairs), `num_gt_ids_gallery` of the labelled gallery (as train_al.py:310).

Un-clustered images: the base's -1 become unique singleton labels before NP3 (as generate_pseudo_labels, train_al.py:635-648); after NP3 (and the merge step) clusters of size 1 are returned as -1 (the base's
"un-clustered", which it drops from training) and the others are renumbered 0..K-1.  `stage_ask` / `stage_np3` are public so the port gate (G-hook-port) can feed saved states of our own repo.
"""
import os, sys, json, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools", "partner_ub"))


class _FirstView:
    """stands in for sklearn's DBSCAN inside spcl.sampling.consistency for one select() call and answers with the base's own labels"""
    def __init__(self, labels): self.labels = np.asarray(labels).copy()
    def __call__(self, *a, **k): return self
    def fit_predict(self, X): return self.labels.copy()


def unique_singletons(labels):
    lab = np.asarray(labels).astype(np.int64).copy(); m = lab == -1
    lab[m] = np.arange(lab.max() + 1, lab.max() + 1 + int(m.sum()))
    return lab


def to_base_labels(labels):
    """post-NP3 labels (no -1) -> the base's convention: size-1 clusters = -1, the rest renumbered 0..K-1 (ascending old id)"""
    lab = np.asarray(labels).astype(np.int64); ids, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    keep = cnt >= 2; newid = -np.ones(len(ids), np.int64); newid[keep] = np.arange(int(keep.sum()))
    return newid[inv]


class AASHook:
    mode = "aas"

    def __init__(self, *, eps, epochs, logs_dir, k1=30, k2=6, extra_flags=(), np3_min_samples=4, save_labels=True, eval_step=None, **cfg):
        import spcl.utils.constrained_clustering as cc
        from al_hook._args import repo_parser
        import wr10k_split as W
        from spcl.sampling.consistency import ConsistencySampling
        from spcl.utils.run_record import RunRecord, dataset_of_train_index
        from infra import merge_oracle as MO
        self.cc, self.MO = cc, MO
        parser = repo_parser()
        flags = ["-d", "wildlife", "--subset", "combined", "-s", "ConSam", "--seed", "1", "--split-seed", "0", "--canonical-pairs", "--eps", str(eps), "--epochs", str(epochs),
                 "--eval-step", str(eval_step if eval_step else epochs // 5), "--k1", str(k1), "--k2", str(k2), "--logs-dir", logs_dir] + list(extra_flags)
        self.args = parser.parse_args(flags); MO.check_args(self.args, parser)
        cc.CANONICAL_PAIRS = bool(self.args.canonical_pairs); cc.NP3_PER_CLUSTER_SKIP = bool(self.args.np3_per_cluster_skip)       # process-wide switches, as train_al.py:263-270
        os.makedirs(logs_dir, exist_ok=True); self.logs_dir = logs_dir; self.np3_min = np3_min_samples
        self.ds = W.load_ours()
        self.gt = [pid for _, pid, _ in sorted(self.ds.train)]
        self.sampler = ConsistencySampling(thresh=self.args.eps, min_samples=4, metric="precomputed", num_gt_ids_gallery=np.unique(np.array(self.ds.gallery)[:, 1]).shape[0], args=self.args)
        self.sampler.set_gt_labels(self.gt)
        self.pair_ds = dataset_of_train_index(self.ds)
        self.record = RunRecord(logs_dir, self.args, len(self.ds.train), pair_dataset=self.pair_ds)
        self.ml, self.cl = [], []
        self.save_labels = save_labels; self.cap_log = None; self.mlcl_before = (0, 0); self.last_first_view = None
        os.makedirs(f"{logs_dir}/labels", exist_ok=True)

    # ---- the AL cycle epochs: epoch >= al_offset and (epoch - al_offset) % eval_step == 0  (train_al.py:455-459)
    def is_cycle(self, epoch): return epoch >= self.args.al_offset and (epoch - self.args.al_offset) % self.args.eval_step == 0

    def stage_ask(self, epoch, features, first_view_labels, rerank_dist):
        """train_al.py:455-500: budget rule, ConSam select against the base's own clustering, the cycle-0 cut, the [record] line.  Only at AL cycle epochs."""
        import torch
        MO, sampler, args = self.MO, self.sampler, self.args
        self.cap_log = MO.limit_budget(args, sampler, epoch, len(sampler.ml_pairs) + len(sampler.cl_pairs))
        self.mlcl_before = (len(sampler.ml_pairs), len(sampler.cl_pairs))
        import spcl.sampling.consistency as SC
        orig = SC.DBSCAN; SC.DBSCAN = _FirstView(first_view_labels)
        try:
            f = features if torch.is_tensor(features) else torch.from_numpy(np.asarray(features))
            self.ml, self.cl = sampler.select(features=f, rerank_dist=np.asarray(rerank_dist), gt_labels=self.gt)
        finally:
            SC.DBSCAN = orig
        if args.consam_cycle0_cut and epoch == args.al_offset: MO.cut_last(sampler, args.consam_cycle0_cut)
        print("#Constraints:", len(self.ml) + len(self.cl)); print("#ML Constraints:", len(self.ml)); print("#CL Constraints:", len(self.cl))
        r = self.record.cycle(epoch, sampler, self.ml, self.cl)
        print("[record]", json.dumps({k: v for k, v in r.items() if k != "dataset_endpoints"}, default=str), flush=True)

    def stage_np3(self, labels_with_unique_outliers, rerank_dist):
        """train_al.py:748-755: NP3 with every accumulated pair"""
        return self.cc.constrained_clustering(np.array(labels_with_unique_outliers), np.asarray(rerank_dist), "~DBSCAN", min_samples=self.np3_min, ml_pairs=self.ml, cl_pairs=self.cl)

    def stage_merge(self, epoch, labels_pre, labels_post, features, rerank_dist):
        return labels_post          # aas: no merge questions (Q30Hook overrides)

    def __call__(self, epoch, features, labels, rerank_dist=None):
        t0 = time.monotonic(); labels = np.asarray(labels)
        assert rerank_dist is not None, "aas needs the base's rerank distance"
        n_cl_in = len(set(labels.tolist()) - {-1}); n_out_in = int((labels == -1).sum())
        if self.is_cycle(epoch): self.stage_ask(epoch, features, labels, rerank_dist)
        self.ml, self.cl = self.sampler.ml_pairs, self.sampler.cl_pairs          # the sampler's lists (what train_al holds between cycles)
        pre = unique_singletons(labels)
        post = self.stage_np3(pre, rerank_dist)
        post = self.stage_merge(epoch, pre, post, features, rerank_dist)
        out = to_base_labels(post)
        n_cl_out = len(set(out.tolist()) - {-1}); n_out = int((out == -1).sum())
        if self.save_labels:
            d = f"{self.logs_dir}/labels"
            np.save(f"{d}/epoch{epoch}_labels_in.npy", labels.astype(np.int32)); np.save(f"{d}/epoch{epoch}_labels_pre.npy", pre.astype(np.int32))
            np.save(f"{d}/epoch{epoch}_labels_post.npy", np.asarray(post).astype(np.int32)); np.save(f"{d}/epoch{epoch}_labels_base.npy", out.astype(np.int32))
        print(f"[hook-{self.mode}] epoch {epoch}: base clusters {n_cl_in} + {n_out_in} un-clustered -> {n_cl_out} clusters + {n_out} un-clustered; trained-on images {len(out) - n_out}; "
              f"ML {len(self.sampler.ml_pairs)} CL {len(self.sampler.cl_pairs)}; {time.monotonic() - t0:.1f}s", flush=True)
        return out

    # ---- resume: what the hook holds between epochs (the merge history lives in <logs_dir>/merge_fuse, written by infra.merge_fuse)
    def state_dict(self):
        s = self.sampler
        return dict(ml=[(int(i), int(j)) for i, j in s.ml_pairs], cl=[(int(i), int(j)) for i, j in s.cl_pairs], cap_base_n=getattr(s, "_cap_base_n", None), n=int(s.n),
                    mlcl_before=self.mlcl_before)

    def load_state_dict(self, d):
        s = self.sampler; s.set_constraints(list(map(tuple, d["ml"])), list(map(tuple, d["cl"]))); self.ml, self.cl = s.ml_pairs, s.cl_pairs
        if d.get("cap_base_n") is not None: s._cap_base_n = d["cap_base_n"]
        s.n = d["n"]; self.mlcl_before = tuple(d["mlcl_before"])

    def finish(self):
        self.record.d["status"] = "finished"; self.record.flush()

    def write_constraints(self, path):
        """the final accumulated ML/CL pairs (all answers asked in this run), for a later stage that only applies them (PurificationReID's student)"""
        json.dump(dict(ml=[(int(i), int(j)) for i, j in self.sampler.ml_pairs], cl=[(int(i), int(j)) for i, j in self.sampler.cl_pairs]), open(path, "w"))


class AASFrozenHook(AASHook):
    """mode `aas_frozen`: no new questions, ever; the accumulated constraints of an earlier stage (--ub-constraints) are applied by NP3 at every clustering (PurificationReID student stage)"""
    mode = "aas_frozen"
    def __init__(self, *, constraints, **cfg):
        super().__init__(**cfg)
        d = json.load(open(constraints)); self.sampler.set_constraints([tuple(p) for p in d["ml"]], [tuple(p) for p in d["cl"]]); self.ml, self.cl = self.sampler.ml_pairs, self.sampler.cl_pairs
        print(f"[hook-aas_frozen] constraints loaded from {constraints}: ML {len(self.ml)} CL {len(self.cl)}", flush=True)
    def is_cycle(self, epoch): return False
