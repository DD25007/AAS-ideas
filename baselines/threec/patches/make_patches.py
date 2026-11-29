"""3C (00d76d9), CCC/main.py (HDC): the four patches of Phase UB (pattern of ../../clustercontrast/patches/make_patches.py).
  01_compat_data_eval   WR10k adapter; package-qualified imports (trainer.py, memory_table.py, evaluator.py, faiss_rerank.py: the unqualified `utils` / `models` only work with CCC/ on sys.path and would shadow our
                        utils.py); daal4py optional (only `--hdc-init k-means++` needs it; the recipe uses k-means++2); no cross-run warm-up checkpoint cache (it is keyed by dataset name only: a second run would skip
                        the 10 DBSCAN warm-up epochs of the first); no in-training evaluation; the final model is saved; Phase UB flags
  02_sq224              `--train-input sq224`: 224x224 (3C's own Resize([h, w]) is already torchvision's default interpolation, so only the size changes)
  03_resume             default-off per-epoch resume
  04_hook               label-free K for HDC (and the oracle-K arm) and the AL hook on the clustering output of both phases (DBSCAN warm-up and HDC); when the hook changed the labels the cluster memory is rebuilt
                        from the new labels (mean of the members' features, L2-normalised: what HDC's own centroids are)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "partner_ub"))
from patchlib import Stager
S = Stager(os.path.join(HERE, "..", "upstream"), HERE, "/bhallukah/dd25007/phaseUB/tmp/work_threec")
F = "CCC/main.py"

S.edit("CCC/trainer.py", "from utils.loss import SoftTripletLoss, CrossEntropyLabelSmooth\nfrom utils import AverageMeter\n", "from CCC.utils.loss import SoftTripletLoss, CrossEntropyLabelSmooth  # Phase UB: package-qualified\nfrom CCC.utils import AverageMeter\n")
S.edit("CCC/utils/memory_table.py", "from models.cm import ClusterMemory\n", "from CCC.models.cm import ClusterMemory  # Phase UB: package-qualified\n")
S.edit("CCC/evaluator.py", "from utils.rerank2 import re_ranking2\n", "from CCC.utils.rerank2 import re_ranking2  # Phase UB: package-qualified\n")
S.edit("CCC/utils/faiss_rerank.py", "try:\n    from utils.faiss_utils import search_index_pytorch, search_raw_array_pytorch, index_init_gpu, index_init_cpu\nexcept:\n    from faiss_utils import search_index_pytorch, search_raw_array_pytorch, index_init_gpu, index_init_cpu\n",
       "from CCC.utils.faiss_utils import search_index_pytorch, search_raw_array_pytorch, index_init_gpu, index_init_cpu  # Phase UB: package-qualified\n")
S.edit("CCC/HDC/HDC_fix2.py", "from daal4py.sklearn._utils import getFPType\ntry:\n    from daal4py.sklearn.cluster._k_means_0_23 import _daal4py_compute_starting_centroids\nexcept:\n    from daal4py.sklearn.cluster.k_means import _daal4py_compute_starting_centroids\n",
       "try:  # Phase UB: daal4py (Intel oneDAL) is used only by `--hdc-init k-means++` (kmeans_plusplus); the recipe uses k-means++2\n    from daal4py.sklearn._utils import getFPType\n    try:\n        from daal4py.sklearn.cluster._k_means_0_23 import _daal4py_compute_starting_centroids\n    except:\n        from daal4py.sklearn.cluster.k_means import _daal4py_compute_starting_centroids\nexcept ImportError:\n    getFPType = None\n    _daal4py_compute_starting_centroids = None\n")
S.edit(F, "from CCC.utils.faiss_rerank import compute_jaccard_distance\n", "from CCC.utils.faiss_rerank import compute_jaccard_distance\nimport ub_common as UB  # Phase UB\n")
S.edit(F, "    load_warmup_ckpt = args.warmup_iters > 0\n", "    load_warmup_ckpt = False  # Phase UB: no cross-run warm-up checkpoint cache (keyed by dataset name only)\n")
S.edit("CCC/HDC/distances.py", "    return 1 / np.sqrt(2) * np.complex64(np.cos(alpha * np.pi * X) + 1j * np.sin(alpha * np.pi * X))\n", "    return np.float32(1 / np.sqrt(2)) * np.complex64(np.cos(alpha * np.pi * X) + 1j * np.sin(alpha * np.pi * X))  # Phase UB: NumPy 2 (NEP 50) promotes a float64 scalar times a complex64 array to complex128; upstream (NumPy 1, value-based casting) kept complex64, which the Cython kernel _harmonic_discrepancy requires (float32)\n")
S.edit(F, "    os.makedirs(ckpt_dir)\n", "    os.makedirs(ckpt_dir, exist_ok=True)  # Phase UB: --ckpt-dir == --log-dir (the final checkpoint sits next to the logs), so Logger has already created this directory\n")
S.edit(F, "    dataset = create(args.dataset, args.root_dir)\n", "    dataset = UB.wr10k()  # Phase UB: WildlifeReID-10k through our repo's own split code (pool = train, camera id 0 for every image)\n")
S.edit(F, "        if (i_epoch + 1) >= args.eval_start_epoch and ((i_epoch+1) % args.eval_step_epoch == 0 or i_epoch == 0):\n", "        if False:  # Phase UB: no in-training evaluation (tools/partner_ub/eval_external.py evaluates the final checkpoint)\n")
S.edit(F, "    print('Training complete')\n", "    # Phase UB: the final-epoch model is the result (no best-on-test selection)\n    torch.save({'state_dict': model.state_dict(), 'epoch': args.num_epochs}, osp.join(args.ckpt_dir, 'checkpoint_final.pth.tar'))\n    print('Training complete')\n")
S.edit(F, "    args = config().parse_args()\n", "    _parser = config()\n    UB.add_args(_parser)  # Phase UB\n    args = _parser.parse_args()\n")
S.commit("compat_data_eval")

S.edit(F, "    args = _parser.parse_args()\n", "    args = _parser.parse_args()\n    if args.train_input == 'sq224':  # Phase UB: 3C's Resize([h, w]) already uses torchvision's default interpolation\n        args.height, args.width = 224, 224\n")
S.commit("sq224")

S.edit(F, "    for i_epoch in range(args.num_epochs):\n", "    hook = UB.make_hook(args, args.num_epochs, args.dbscan_eps, args.jaccard_k1, args.jaccard_k2) if not args.no_jaccard else None  # Phase UB\n    start_epoch, _ = UB.load_resume(args, args.num_epochs, dict(model=model, optimizer=optimizer, scheduler=scheduler), hook)\n    for i_epoch in range(start_epoch, args.num_epochs):\n")
S.edit(F, "            logger.save_config(osp.join(warmup_ckpt_dir, 'config.ini'))\n\n    # Phase UB: the final-epoch model", "            logger.save_config(osp.join(warmup_ckpt_dir, 'config.ini'))\n\n        UB.save_resume(args, i_epoch, args.num_epochs, dict(model=model, optimizer=optimizer, scheduler=scheduler), hook)\n\n    # Phase UB: the final-epoch model")
S.commit("resume")

S.edit(F, "            memory.pseudo_labels = warmup_cluster.fit_predict(rerank_dist)\n", "            memory.pseudo_labels = warmup_cluster.fit_predict(rerank_dist)\n            memory.pseudo_labels = UB.apply_hook(hook, args, i_epoch, features, memory.pseudo_labels, rerank_dist)  # Phase UB: the AL hook on the DBSCAN warm-up clustering (off = unchanged labels)\n")
S.edit(F, """                print('(Jaccard distance using {:.5}s.)'.format(time.time() - start), end=' ')
                memory.update_labels(features, args.hdc_outlier, rerank_dist,
                                     camera_indexes=camera_indexes, min_instances=args.cluster_min_instances)
""", """                print('(Jaccard distance using {:.5}s.)'.format(time.time() - start), end=' ')
                cluster.n_clusters = UB.hdc_k(args, i_epoch, rerank_dist)  # Phase UB: label-free K (or the oracle-K arm); the fixed --num-clusters is never used by HDC
                memory.update_labels(features, args.hdc_outlier, rerank_dist,
                                     camera_indexes=camera_indexes, min_instances=args.cluster_min_instances)
                _lab0 = np.array(memory.pseudo_labels)  # Phase UB: the AL hook on HDC's output (the first view); off = unchanged labels
                _lab = UB.apply_hook(hook, args, i_epoch, features, _lab0, rerank_dist)
                if not np.array_equal(_lab, _lab0):  # labels changed: rebuild the cluster memory from them (mean of the members' features, L2-normalised)
                    memory.pseudo_labels = _lab
                    memory.num_clusters = len(set(_lab.tolist()) - {-1})
                    memory.cluster_memory.features = F.normalize(generate_cluster_features(_lab, features), dim=1).to(device)
""")
S.edit(F, "    print('Training complete')\n", "    UB.finish_hook(hook, args)  # Phase UB: the hook closes its record\n    print('Training complete')\n")
S.commit("hook")
print("patches written:", sorted(f for f in os.listdir(HERE) if f.endswith(".patch")))
