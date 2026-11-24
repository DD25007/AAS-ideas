"""mode `nodq30` (owner addendum 2, 25 Nov 2026; replaces the deleted `q30` mode that used the DINOv2-L view): our Q30 without DINOv2 (Phase MS0 Part A's NOD-Q30) on top of `aas`, on another base.  The merge round is
train_al.py:763-805 line by line, calling ours.nod.cycle.cycle_step (ported unchanged from branch ms0-msi: candidates = the 20 nearest same-dataset units by memory-bank centroid cosine, scorer = the E1 logistic regression on the 5
non-DINOv2 features, round-1 order = bank centroid cosine) and infra.merge_oracle (add_answers, update_record).  The "memory bank" is the set of features the base clusters on (`features` passed to the hook), L2-normalised exactly as
train_al.py:772 normalises memory.features.  No DINOv2 file is opened (the guard raises if one is); the species view is the label-free dataset metadata (`--merge-species-cache`).  The questions' answers come from the answer key.
The flags (Q = round_half_up(0.30 N_s^B), rounds, warm-up, refit, cut, cap, --merge-queries fuse_u, --merge-no-dino) are passed in `extra_flags` by tools/partner_ub/plan.py exactly as Phase R's plan.py builds them."""
import json, time
import numpy as np
from .aas import AASHook


class NODQ30Hook(AASHook):
    mode = "nodq30"

    def __init__(self, **cfg):
        super().__init__(**cfg)
        from infra import merge_fuse as MF
        from ours.nod import cycle as NC, guard, setting
        self.MF, self.NC, self.guard = MF, NC, guard; args = self.args
        assert args.merge_queries == "fuse_u" and args.merge_no_dino, "nodq30 needs --merge-queries fuse_u --merge-no-dino in extra_flags"
        NC.check_args(args); guard.install(); setting.check(args, self.ds)                      # the flag combination of the Q30 command line, the guard (idempotent), L0 pool only
        paths = [f for f, _, _ in sorted(self.ds.train)]
        self.species, self.sp_info = MF.load_species(args.merge_species_cache, paths)
        self.gt_ids = np.unique(np.array(self.gt), return_inverse=True)[1]
        self.ds_ids = np.unique(np.array(self.pair_ds), return_inverse=True)[1]; self.ds_names = sorted(set(self.pair_ds))

    def stage_merge(self, epoch, labels_pre, labels_post, features, rerank_dist, normalize=True):
        MO, args, sampler = self.MO, self.args, self.sampler
        if not MO.active(args, epoch): return labels_post
        import torch, torch.nn.functional as F
        f = features if torch.is_tensor(features) else torch.from_numpy(np.asarray(features))
        mfeat = (F.normalize(f.detach().float(), dim=1) if normalize else f.detach().float()).cpu().numpy()      # normalize=False only for the port gate, which feeds the repo's own already-normalised bank
        post = np.asarray(labels_post).astype(np.int64); units_before = len(np.unique(post)); t0 = time.monotonic()
        answers, mstats = self.NC.cycle_step(args, epoch, post, mfeat, self.ml, self.cl, self.gt_ids, self.ds_ids, self.ds_names, self.species, np.asarray(rerank_dist), self.mlcl_before)
        assert not mstats["order_uses_gt"], "ground truth read by the ordering of a non-oracle merge mode"
        assert mstats["checks"]["self_pair"] == 0 and mstats["checks"]["repeated"] == 0, f"invalid merge questions: {mstats['checks']}"
        assert mstats["dino_access"] == 0, f"DINO_ACCESS={mstats['dino_access']}"
        mstats.update(self.sp_info)
        assert self.ml is sampler.ml_pairs and self.cl is sampler.cl_pairs
        self.last_answers = [(int(a), int(b), bool(s)) for a, b, s in answers]; self.last_mstats = mstats        # kept for the port gate
        MO.add_answers(sampler, answers)
        out = self.cc.constrained_clustering(np.array(labels_pre).copy(), np.asarray(rerank_dist), "~DBSCAN", min_samples=self.np3_min, ml_pairs=self.ml, cl_pairs=self.cl)
        mstats["units_after"] = len(np.unique(out)); mstats["units_before"] = units_before; mstats["merge_step_seconds"] = round(time.monotonic() - t0, 1)
        mstats["by_dataset"] = {self.ds_names[int(k)]: v for k, v in mstats.pop("by_dataset_index").items()}; mstats["epoch"] = int(epoch)
        print("[merge-queries]", json.dumps(mstats), flush=True)
        if args.merge_epochs and not self.is_cycle(epoch): MO.update_record_off_cycle(self.record, epoch, self.ml, self.cl, mstats)
        else: MO.update_record(self.record, epoch, sampler, self.ml, self.cl, mstats, self.cap_log)
        return out
