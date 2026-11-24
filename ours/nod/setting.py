"""Setting guard (owner, Phase MS0): AAS's own setting L0 only.  Called at the start of every --merge-no-dino run (ours/hooks.py setting_guard)."""
import hashlib
import json

N_POOL, N_IDS = 20565, 1488
L1L2_FLAGS = ("full_supervision", "full_supervision_gallery", "force", "pool_subset", "g1", "g2", "g1_level", "g2_level", "gallery_levels", "oracle_merge")


def check(args, dataset):
    bad = [f for f in L1L2_FLAGS if getattr(args, f, None) not in (None, False, "", 0, "off")]
    assert not bad, f"L1/L2 or supervision flags are not allowed in a Phase MS0 run: {bad}"
    train = sorted(dataset.train)
    ids = {pid for _, pid, _ in train}
    paths = [f for f, _, _ in train]
    info = dict(n_train=len(train), n_identities=len(ids), paths_sha256=hashlib.sha256("\n".join(paths).encode()).hexdigest(), setting="L0",
                gallery_images_in_train=int(len(set(paths) & {g[0] for g in dataset.gallery})), query_images_in_train=int(len(set(paths) & {q[0] for q in dataset.query})))
    assert info["n_train"] == N_POOL and info["n_identities"] == N_IDS, f"training set is not the L0 pool: {info}"
    assert info["gallery_images_in_train"] == 0 and info["query_images_in_train"] == 0, f"gallery/query images in the training set: {info}"
    print("[nod-setting] " + json.dumps(info), flush=True)
    return info
