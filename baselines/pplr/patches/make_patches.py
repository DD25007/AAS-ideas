"""PPLR (5337193), camera-free script examples/train_pplr.py: the four patches of Phase UB (pattern of ../../clustercontrast/patches/make_patches.py).
  01_compat_data_eval   WR10k adapter; no in-training evaluation / best-on-test selection; the final model is saved
  02_sq224              `--train-input sq224` at the two Resize calls
  03_resume             default-off per-epoch resume (model, optimiser, scheduler, cross-agreement score log, RNG, hook state)
  04_hook               the AL hook inside compute_pseudo_labels, after DBSCAN, before outliers get their unique ids"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "partner_ub"))
from patchlib import Stager
S = Stager(os.path.join(HERE, "..", "upstream"), HERE, "/bhallukah/dd25007/phaseUB/tmp/work_pplr")
F = "examples/train_pplr.py"

S.edit(F, "from pplr.utils.faiss_rerank import compute_ranked_list, compute_jaccard_distance\n", "from pplr.utils.faiss_rerank import compute_ranked_list, compute_jaccard_distance\nimport ub_common as UB  # Phase UB\n")
S.edit(F, "    root = data_dir\n    dataset = datasets.create(name, root)\n    return dataset\n", "    # Phase UB: WildlifeReID-10k through our repo's own split code (pool = train, camera id 0 for every image)\n    return UB.wr10k()\n")
S.edit(F, "    test_loader = get_test_loader(dataset, args.height, args.width, args.batch_size, args.workers)\n", "    # Phase UB: no in-training evaluation (tools/partner_ub/eval_external.py evaluates the final checkpoint)\n")
S.edit(F, "    # evaluator\n    evaluator = Evaluator(model)\n\n", "")
S.edit(F, """        # evaluation
        if ((epoch+1) % args.eval_step == 0) or (epoch == args.epochs-1):
            mAP = evaluator.evaluate(test_loader, dataset.query, dataset.gallery, cmc_flag=False)

            if mAP > best_mAP:
                best_mAP = mAP
                torch.save(model.state_dict(), osp.join(args.logs_dir, 'best.pth'))
            print('\\n* Finished epoch {:3d}  model mAP: {:5.1%} best: {:5.1%}\\n'.format(epoch, mAP, best_mAP))

""", "")
S.edit(F, """    torch.save(model.state_dict(), osp.join(args.logs_dir, 'last.pth'))
    np.save(osp.join(args.logs_dir, 'scores.npy'), score_log.numpy())

    # results
    model.load_state_dict(torch.load(osp.join(args.logs_dir, 'best.pth')))
    evaluator.evaluate(test_loader, dataset.query, dataset.gallery, cmc_flag=True)
""", """    # Phase UB: the final-epoch model is the result (no best-on-test selection)
    torch.save({'state_dict': model.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))
    np.save(osp.join(args.logs_dir, 'scores.npy'), score_log.numpy())
""")
S.edit(F, "    parser.add_argument('--eps', type=float, default=0.5,\n                        help=\"distance threshold for DBSCAN\")\n", "    parser.add_argument('--eps', type=float, default=0.5,\n                        help=\"distance threshold for DBSCAN\")\n    UB.add_args(parser)\n")
S.edit("pplr/utils/faiss_utils.py", "    return faiss.cast_integer_to_long_ptr(\n        x.storage().data_ptr() + x.storage_offset() * 8)\n", "    return faiss.cast_integer_to_idx_t_ptr(  # Phase UB: the faiss 1.14 name of cast_integer_to_long_ptr (what the other bases' copies of this file already use)\n        x.data_ptr())\n")
S.commit("compat_data_eval")

S.edit(F, "best_mAP = 0\n", "best_mAP = 0\n_RESIZE_KW = {'interpolation': 3}  # Phase UB: --train-input sq224 empties it (torchvision's default interpolation)\n")
S.edit(F, "T.Resize((height, width), interpolation=3)", "T.Resize((height, width), **_RESIZE_KW)", n=2)
S.edit(F, "    args = parser.parse_args()\n\n    if args.seed is not None:", "    args = parser.parse_args()\n    if args.train_input == 'sq224':  # Phase UB\n        args.height, args.width = 224, 224\n        _RESIZE_KW.clear()\n\n    if args.seed is not None:")
S.commit("sq224")

S.edit(F, "    score_log = torch.FloatTensor([])\n    for epoch in range(args.epochs):\n", "    score_log = torch.FloatTensor([])\n    hook = UB.make_hook(args, args.epochs, args.eps, 30, 6)  # Phase UB\n    start_epoch, _ex = UB.load_resume(args, args.epochs, dict(model=model, optimizer=optimizer, lr_scheduler=lr_scheduler), hook)\n    if _ex: score_log = _ex['score_log']\n    for epoch in range(start_epoch, args.epochs):\n")
S.edit(F, "        if epoch == 0:\n            cluster = DBSCAN(", "        if epoch == start_epoch:\n            cluster = DBSCAN(")
S.edit(F, "        lr_scheduler.step()\n", "        lr_scheduler.step()\n        UB.save_resume(args, epoch, args.epochs, dict(model=model, optimizer=optimizer, lr_scheduler=lr_scheduler), hook, extra=dict(score_log=score_log))\n")
S.commit("resume")

S.edit(F, "def compute_pseudo_labels(features, cluster, k1):\n    mat_dist = compute_jaccard_distance(features, k1=k1, k2=6)\n    ids = cluster.fit_predict(mat_dist)\n", "def compute_pseudo_labels(features, cluster, k1, hook=None, args=None, epoch=0):\n    mat_dist = compute_jaccard_distance(features, k1=k1, k2=6)\n    ids = cluster.fit_predict(mat_dist)\n    ids = UB.apply_hook(hook, args, epoch, features, ids, mat_dist)  # Phase UB: the AL hook (off = unchanged labels)\n")
S.edit(F, "compute_pseudo_labels(features_g, cluster, args.k1)", "compute_pseudo_labels(features_g, cluster, args.k1, hook, args, epoch)")
S.edit(F, "    np.save(osp.join(args.logs_dir, 'scores.npy'), score_log.numpy())\n", "    np.save(osp.join(args.logs_dir, 'scores.npy'), score_log.numpy())\n" + '    UB.finish_hook(hook, args)  # Phase UB: the hook closes its record\n')
S.commit("hook")
print("patches written:", sorted(f for f in os.listdir(HERE) if f.endswith(".patch")))
