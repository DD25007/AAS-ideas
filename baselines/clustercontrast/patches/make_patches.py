"""ClusterContrast (57b62e9): the four patches of Phase UB, built from upstream/ by exact string edits (tools/partner_ub/patchlib.py).  usage: python patches/make_patches.py
  01_compat_data_eval   the WR10k adapter instead of Market-1501; no in-training evaluation / test-set model selection; the final checkpoint is saved; Phase UB flags
  02_sq224              `--train-input sq224`: train and cluster-feature Resize at 224x224 with torchvision's default interpolation (train_al.py:85-87,228-231); default unchanged
  03_resume             default-off per-epoch resume (tools/partner_ub/ub_common.py)
  04_hook               the AL hook call where DBSCAN's labels become pseudo-labels"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "partner_ub"))
from patchlib import Stager
S = Stager(os.path.join(HERE, "..", "upstream"), HERE, "/bhallukah/dd25007/phaseUB/tmp/work_clustercontrast")
F = "examples/cluster_contrast_train_usl.py"

# ---- 01
S.edit(F, "from clustercontrast.utils.serialization import load_checkpoint, save_checkpoint\n", "from clustercontrast.utils.serialization import load_checkpoint, save_checkpoint\nimport ub_common as UB  # Phase UB\n")
S.edit(F, "    root = osp.join(data_dir, name)\n    dataset = datasets.create(name, root)\n    return dataset\n", "    # Phase UB: WildlifeReID-10k through our repo's own split code (pool = train, camera id 0 for every image)\n    return UB.wr10k()\n")
S.edit(F, "    test_loader = get_test_loader(dataset, args.height, args.width, args.batch_size, args.workers)\n\n    # Create model", "    # Phase UB: no in-training evaluation (tools/partner_ub/eval_external.py evaluates the final checkpoint)\n\n    # Create model")
S.edit(F, "    # Evaluator\n    evaluator = Evaluator(model)\n\n", "")
S.edit(F, """        if (epoch + 1) % args.eval_step == 0 or (epoch == args.epochs - 1):
            mAP = evaluator.evaluate(test_loader, dataset.query, dataset.gallery, cmc_flag=False)
            is_best = (mAP > best_mAP)
            best_mAP = max(mAP, best_mAP)
            save_checkpoint({
                'state_dict': model.state_dict(),
                'epoch': epoch + 1,
                'best_mAP': best_mAP,
            }, is_best, fpath=osp.join(args.logs_dir, 'checkpoint.pth.tar'))

            print('\\n * Finished epoch {:3d}  model mAP: {:5.1%}  best: {:5.1%}{}\\n'.
                  format(epoch, mAP, best_mAP, ' *' if is_best else ''))

""", "")
S.edit(F, """    print('==> Test with the best model:')
    checkpoint = load_checkpoint(osp.join(args.logs_dir, 'model_best.pth.tar'))
    model.load_state_dict(checkpoint['state_dict'])
    evaluator.evaluate(test_loader, dataset.query, dataset.gallery, cmc_flag=True)
""", """    # Phase UB: the final-epoch model is the result (no best-on-test selection)
    torch.save({'state_dict': model.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))
""")
S.edit(F, "    parser.add_argument('--no-cam',  action=\"store_true\")\n", "    parser.add_argument('--no-cam',  action=\"store_true\")\n    UB.add_args(parser)\n")
S.commit("compat_data_eval")

# ---- 02
S.edit(F, "start_epoch = best_mAP = 0\n", "start_epoch = best_mAP = 0\n_RESIZE_KW = {'interpolation': 3}  # Phase UB: --train-input sq224 empties it (torchvision's default interpolation)\n")
S.edit(F, "T.Resize((height, width), interpolation=3)", "T.Resize((height, width), **_RESIZE_KW)", n=2)
S.edit(F, "    args = parser.parse_args()\n\n    if args.seed is not None:", "    args = parser.parse_args()\n    if args.train_input == 'sq224':  # Phase UB\n        args.height, args.width = 224, 224\n        _RESIZE_KW.clear()\n\n    if args.seed is not None:")
S.commit("sq224")

# ---- 03
S.edit(F, "    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=0.1)\n", "    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=0.1)\n    hook = UB.make_hook(args, args.epochs, args.eps, args.k1, args.k2)  # Phase UB\n    start_epoch, _ = UB.load_resume(args, args.epochs, dict(model=model, optimizer=optimizer, lr_scheduler=lr_scheduler), hook)\n")
S.edit(F, "    for epoch in range(args.epochs):\n", "    for epoch in range(start_epoch, args.epochs):\n")
S.edit(F, "            if epoch == 0:\n                # DBSCAN cluster", "            if epoch == start_epoch:\n                # DBSCAN cluster")
S.edit(F, "        lr_scheduler.step()\n", "        lr_scheduler.step()\n        UB.save_resume(args, epoch, args.epochs, dict(model=model, optimizer=optimizer, lr_scheduler=lr_scheduler), hook)\n")
S.commit("resume")

# ---- 04
S.edit(F, "            pseudo_labels = cluster.fit_predict(rerank_dist)\n", "            pseudo_labels = cluster.fit_predict(rerank_dist)\n            pseudo_labels = UB.apply_hook(hook, args, epoch, features, pseudo_labels, rerank_dist)  # Phase UB: the AL hook (off = unchanged labels)\n")
S.edit(F, "    torch.save({'state_dict': model.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))\n", "    torch.save({'state_dict': model.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))\n" + '    UB.finish_hook(hook, args)  # Phase UB: the hook closes its record\n')
S.commit("hook")
print("patches written:", sorted(f for f in os.listdir(HERE) if f.endswith(".patch")))
